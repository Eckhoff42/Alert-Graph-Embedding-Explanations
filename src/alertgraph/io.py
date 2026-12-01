"""Persisting built alert graphs.

Graphs are pickled as plain `networkx.DiGraph` objects, so a reloaded graph is
exactly what the builder produced -- node vectors, edge vectors and the
human-readable matched properties included.

Node feature vectors are mostly one-hot, so the payload compresses very well;
files are gzipped by default.
"""

from __future__ import annotations

import gzip
import pickle
from collections.abc import Sequence
from pathlib import Path

import networkx as nx

FORMAT = "alertgraph-graphs"
VERSION = 1
PICKLE_PROTOCOL = 5


def save_graphs(
    graphs: Sequence[nx.DiGraph],
    path: str | Path,
    *,
    preset: str | None = None,
    config: dict | None = None,
    node_feature_dim: int | None = None,
    node_feature_layout: list[dict] | None = None,
    node_schema_fingerprint: str | None = None,
    compress: bool = True,
) -> Path:
    """Pickle `graphs` to `path`, with enough metadata to be self-describing.

    `.gz` is appended when compressing and not already present.
    """
    path = Path(path)
    if compress and path.suffix != ".gz":
        path = path.with_suffix(path.suffix + ".gz")
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "format": FORMAT,
        "version": VERSION,
        "preset": preset,
        "config": config,
        "node_feature_dim": node_feature_dim,
        "node_feature_layout": node_feature_layout,
        "node_schema_fingerprint": node_schema_fingerprint,
        "n_graphs": len(graphs),
        "graphs": list(graphs),
    }
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=PICKLE_PROTOCOL)
    return path


def _read_payload(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not an alertgraph graph file")
    if payload.get("version") != VERSION:
        raise ValueError(
            f"{path} has format version {payload.get('version')}, expected {VERSION}"
        )
    return payload


def load_graphs(path: str | Path) -> list[nx.DiGraph]:
    """Load graphs written by `save_graphs`. Handles `.pkl` and `.pkl.gz`."""
    return _read_payload(Path(path))["graphs"]


def load_payload(path: str | Path) -> dict:
    """Load graphs plus the metadata recorded alongside them."""
    return _read_payload(Path(path))


def check_compatible(paths: Sequence[str | Path]) -> str:
    """Verify several graph files share one node feature space.

    Vectors from schemas fitted separately are not comparable even when they
    happen to have the same width, so combining them silently corrupts a
    dataset. Raises ValueError on a mismatch; returns the shared fingerprint.
    """
    seen: dict[str | None, list[str]] = {}
    for path in paths:
        payload = _read_payload(Path(path))
        seen.setdefault(payload.get("node_schema_fingerprint"), []).append(str(path))
    if len(seen) > 1:
        lines = "\n".join(
            f"  {fp or 'unknown'}: {', '.join(files)}" for fp, files in sorted(
                seen.items(), key=lambda kv: str(kv[0]))
        )
        raise ValueError("graph files do not share a node feature space:\n" + lines)
    fingerprint = next(iter(seen))
    if fingerprint is None:
        raise ValueError("graph files carry no schema fingerprint; rebuild them")
    return fingerprint
