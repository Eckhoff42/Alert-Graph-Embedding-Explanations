"""Access to the vendored Graph Matching Networks reference implementation.

`Graph-Matching-Networks/GMN/` is upstream code (Li et al. 2019) and is left
byte-identical, so its modules use flat imports -- `graphembeddingnetwork.py`
does `from segment import unsorted_segment_sum` inside `graph_prop_once`. The
directory therefore has to be on `sys.path` before anything there can be
imported.

It is **appended**, never prepended: that directory also holds `utils.py`,
`dataset.py`, `evaluation.py` and `train.py`, and those names are far too
generic to be allowed to shadow anything. Only `graphembeddingnetwork` (which
pulls in `segment`) and `loss` are imported; GMN's own `utils.py` would drag in
`dataset.py` and `graphmatchingnetwork.py` for the sake of two small helpers,
which are reimplemented below instead.
"""

from __future__ import annotations

import collections
import os
import sys
from pathlib import Path

# src/alertgraph/gen/_gmn.py -> src/alertgraph/gen -> src/alertgraph -> src -> repo root
_DEFAULT_GMN_DIR = Path(__file__).resolve().parents[3] / "Graph-Matching-Networks" / "GMN"


def gmn_dir() -> Path:
    """Where the reference implementation lives."""
    return Path(os.environ.get("ALERTGRAPH_GMN_DIR", _DEFAULT_GMN_DIR))


def _ensure_on_path() -> Path:
    path = gmn_dir()
    if not (path / "graphembeddingnetwork.py").exists():
        raise ModuleNotFoundError(
            f"the Graph Matching Networks reference code was not found at {path}.\n"
            "Clone it next to this repository, or point ALERTGRAPH_GMN_DIR at it:\n"
            "  git clone https://github.com/Lin-Yijie/Graph-Matching-Networks"
        )
    text = str(path)
    if text not in sys.path:
        sys.path.append(text)
    return path


_ensure_on_path()

from graphembeddingnetwork import (  # noqa: E402
    GraphAggregator,
    GraphEmbeddingNet,
    GraphEncoder,
)
from loss import euclidean_distance, pairwise_loss  # noqa: E402
from segment import unsorted_segment_sum  # noqa: E402

# GMN batches a set of graphs as one big disconnected graph; this is the tuple
# its model signature expects, reproduced here rather than imported from
# GMN/utils.py (see the module docstring).
GraphData = collections.namedtuple(
    "GraphData",
    ["from_idx", "to_idx", "node_features", "edge_features", "graph_idx", "n_graphs"],
)


def reshape_and_split_tensor(tensor, n_splits: int):
    """Split interleaved rows back into `n_splits` aligned blocks.

    Rows must be laid out `[a0, b0, a1, b1, ...]` for `n_splits=2`; the result
    is `[[a0, a1, ...], [b0, b1, ...]]`. Reproduced from GMN/utils.py.
    """
    feature_dim = tensor.shape[-1]
    tensor = tensor.reshape(-1, feature_dim * n_splits)
    return [tensor[:, feature_dim * i: feature_dim * (i + 1)] for i in range(n_splits)]


__all__ = [
    "GraphAggregator",
    "GraphData",
    "GraphEmbeddingNet",
    "GraphEncoder",
    "euclidean_distance",
    "gmn_dir",
    "pairwise_loss",
    "reshape_and_split_tensor",
    "unsorted_segment_sum",
]
