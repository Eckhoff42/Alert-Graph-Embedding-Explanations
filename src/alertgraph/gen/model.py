"""Building the graph embedding network and running graphs through it."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from ._gmn import (
    GraphAggregator,
    GraphEmbeddingNet,
    GraphEncoder,
    unsorted_segment_sum,
)
from .config import ModelConfig
from .data import EncodedGraph, collate, to_tensors


class ScaledGraphAggregator(GraphAggregator):
    """`GraphAggregator` that honours `mean` and `sqrt_n` aggregation.

    Upstream advertises `{sum, max, mean, sqrt_n}` but only ever calls
    `unsorted_segment_sum` (graphembeddingnetwork.py:415), so `mean` silently
    behaves as `sum` and `max` raises. That is harmless in the paper, where
    every graph has 20 nodes, but these alert graphs run from 2 to 200 -- under
    plain summation a graph's embedding norm grows with its size, so distance
    ends up reporting how *big* two graphs are rather than what they contain.
    """

    def __init__(self, *args, aggregation_type: str = "mean", **kwargs) -> None:
        if aggregation_type not in ("sum", "mean", "sqrt_n"):
            raise ValueError(f"unsupported aggregation_type: {aggregation_type}")
        # Upstream's own sum path is the only one that works; the scaling is
        # applied here instead.
        kwargs.pop("aggregation_type", None)
        super().__init__(*args, aggregation_type="sum", **kwargs)
        self._scaling = aggregation_type

    def forward(self, node_states, graph_idx, n_graphs):
        node_states_g = self.MLP1(node_states)
        if self._gated:
            gates = torch.sigmoid(node_states_g[:, :self._graph_state_dim])
            node_states_g = node_states_g[:, self._graph_state_dim:] * gates

        graph_states = unsorted_segment_sum(node_states_g, graph_idx, n_graphs)
        if self._scaling != "sum":
            counts = torch.bincount(graph_idx, minlength=n_graphs).clamp(min=1)
            counts = counts.to(graph_states.dtype)
            graph_states = graph_states / (
                counts if self._scaling == "mean" else counts.sqrt()
            ).unsqueeze(1)

        if self._graph_transform_sizes:
            graph_states = self.MLP2(graph_states)
        return graph_states


def build_model(
    config: ModelConfig, node_feature_dim: int, edge_feature_dim: int
) -> GraphEmbeddingNet:
    """Assemble encoder + propagation + aggregator.

    `deepcopy` is not defensive style here, it is required:
    `GraphAggregator.build_model` assigns into `node_hidden_sizes[-1]`, so a
    second model built from the same dict comes out a different size.
    """
    spec = copy.deepcopy(config.build_config(node_feature_dim, edge_feature_dim))
    encoder = GraphEncoder(**spec["encoder"])
    aggregator = ScaledGraphAggregator(**spec["aggregator"])
    return GraphEmbeddingNet(encoder, aggregator, **spec["graph_embedding_net"])


def default_device() -> torch.device:
    """`cuda:0` when a GPU is visible, else CPU.

    `ALERTGRAPH_DEVICE` overrides it (e.g. `cpu` to keep a GPU box off the GPU).
    """
    import os

    override = os.environ.get("ALERTGRAPH_DEVICE")
    if override:
        return torch.device(override)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def forward_graphs(model: GraphEmbeddingNet, graphs: list[EncodedGraph]) -> torch.Tensor:
    """Embed a list of graphs in one batched forward pass, on the model's device."""
    device = model_device(model)
    *tensors, n_graphs = to_tensors(collate(graphs))
    return model(*(t.to(device, non_blocking=True) for t in tensors), n_graphs)


@torch.no_grad()
def embed_all(
    model: GraphEmbeddingNet,
    graphs: list[EncodedGraph],
    indices: np.ndarray,
    *,
    node_budget: int = 20000,
    progress=None,
    label: str = "embedding",
) -> np.ndarray:
    """Embed every graph in `indices`, batched by node count.

    Batching on nodes rather than graph count keeps memory flat: these graphs
    range from 2 to 200 nodes, so a fixed graph-count batch would swing by two
    orders of magnitude.
    """
    model.eval()
    out = np.empty((len(indices), _rep_dim(model)), dtype=np.float32)
    task = progress.task(label, len(indices)) if progress else None

    start = 0
    while start < len(indices):
        stop, nodes = start, 0
        while stop < len(indices) and (stop == start or nodes + graphs[indices[stop]].n_nodes <= node_budget):
            nodes += graphs[indices[stop]].n_nodes
            stop += 1
        chunk = [graphs[i] for i in indices[start:stop]]
        out[start:stop] = forward_graphs(model, chunk).cpu().numpy()
        if task:
            task.update(stop - start)
        start = stop

    if task:
        task.close()
    return out


def _rep_dim(model: GraphEmbeddingNet) -> int:
    agg = model._aggregator
    sizes = agg._graph_transform_sizes
    return int(sizes[-1]) if sizes else int(agg._graph_state_dim)


def mean_pool_baseline(graphs: list[EncodedGraph], indices: np.ndarray) -> np.ndarray:
    """Mean of the raw node vectors -- no message passing, no learning.

    These graphs have a median of 2-3 nodes, so most of the signal could
    plausibly live in the node features alone. Unless the trained model beats
    this, it has not earned its propagation layers.
    """
    return np.stack([graphs[i].x.mean(0) for i in indices]).astype(np.float32)
