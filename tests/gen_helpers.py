"""Small in-memory graph sets for the gen tests, with no torch dependency."""

from __future__ import annotations

import numpy as np

from alertgraph.gen.data import EncodedGraph

NODE_DIM = 6
EDGE_DIM = 11


def make_graph(label: str, n_nodes: int = 3, *, seed: int = 0, offset: float = 0.0) -> EncodedGraph:
    """A path graph whose node features sit around `offset`."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(offset, 0.1, (n_nodes, NODE_DIM))).astype(np.float32)
    src = np.arange(n_nodes - 1, dtype=np.int64)
    dst = src + 1
    return EncodedGraph(
        x=x,
        edge_attr=rng.normal(0, 0.1, (len(src), EDGE_DIM)).astype(np.float32),
        src=src, dst=dst, y=label,
    )


def make_set(counts: dict[str, int], *, seed: int = 0) -> tuple[list[EncodedGraph], np.ndarray]:
    """`{"benign": 20, "dirb": 6, ...}` -> graphs plus their label array.

    Each class is centred somewhere different, so a model that learns anything
    at all can separate them.
    """
    graphs, i = [], 0
    for centre, (label, count) in enumerate(sorted(counts.items())):
        for _ in range(count):
            graphs.append(make_graph(label, n_nodes=2 + (i % 4),
                                     seed=seed * 1000 + i, offset=float(centre)))
            i += 1
    return graphs, np.asarray([g.y for g in graphs])
