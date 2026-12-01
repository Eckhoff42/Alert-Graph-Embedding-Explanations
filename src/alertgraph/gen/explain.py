"""Explaining where one alert graph sits in the embedding space, by perturbation.

The model says an incoming graph looks like `attack_x`. It does not say which
of the graph's alerts carried that verdict. This module answers by editing the
graph, embedding the edited graph with the *same* pretrained model, and reading
the answer off how the point moved relative to the known members of `attack_x`
in the training corpus. One edit is one hypothesis; the change in distance to a
class is the attribution.

One perturbation is implemented, `delete_node`: any alert may be deleted. The
graph is not simply cut where the alert stood. Its edges are rewired around it
-- for every edge A -> B into the deleted alert B and every edge B -> C out of
it, a bridge A -> C is added -- so the timelines that ran *through* B still run
from A to C, as they would have if B had never fired and C had matched A
directly. Leaves (out-degree 0, the set `alertgraph.stats` counts as
`n_leaves`) and roots have nothing on one side, so deleting one of those is the
plain removal it always was.

A bridge never displaces an edge that already exists: if A -> C is there, it
keeps its own attributes. Otherwise the bridge is encoded from the two edges it
replaces (`bridge_attr`): the matched property types and IP origins are the
union of both hops, `dt` is their sum -- which is exactly `ts[C] - ts[A]` -- and
the shared-value count is the smaller of the two. Every edge still runs from a
lower node id to a higher one, so the graph stays a DAG and a walk can take
any alert at every step, all the way down to one: a graph of n alerts always
allows exactly n-1 deletions.

Deletions are applied in walk order. Which edges exist after a set of
deletions does not depend on that order -- A -> C is there exactly when some
path from A to C runs only through deleted alerts -- but when two such paths
would each create the same bridge, the first one made wins, so a bridge's
attributes can.

Rewiring makes a split rare but not impossible: an alert with no parents that
was the only link between two of its children, or a leaf that was the only link
between two of its parents, still leaves the graph in two pieces. Each
candidate reports whether it adds a piece rather than this module pretending it
cannot happen. The model is untroubled either way: `collate` already packs
disconnected components and the aggregator means over all nodes.

Distances alone do not say when a walk has left its class, so every state is
also scored against per-class kNN neighbourhoods (`neighbourhood.py`): a
radius calibrated on the class's own members, read as inside, fringe or
outside.

Nothing here is stateful across requests. A perturbed state is addressed by the
sequence of original node ids deleted from it, so undo and branching belong to the
caller and a restarted worker answers identically.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..features import edge_layout
from ..io import load_payload
from . import evaluate
from .config import BENIGN, GenConfig
from .data import EncodedGraph, FeatureStats, encode_graph
from .neighbourhood import Neighbourhoods, held_out_membership

# Only the trained space is explainable. `untrained` would need the run's random
# initialisation reproduced rather than stored, and `meanpool` has no model to
# push a perturbed graph through -- it is the mean of the surviving node vectors
# and the dashboard can compute it without a worker.
SPACE = "trained"


# --------------------------------------------------------------------------
# errors


class ExplainError(ValueError):
    """A request the session refused, carrying a code the UI can branch on."""

    code = "internal"

    def __init__(self, message: str, **detail) -> None:
        super().__init__(message)
        self.detail = detail


class UnknownScenario(ExplainError):
    code = "unknown_scenario"


class UnknownGraph(ExplainError):
    code = "unknown_graph"


class IllegalEdit(ExplainError):
    code = "illegal_edit"


class EmptyGraph(ExplainError):
    code = "empty_graph"


class UnsupportedKind(ExplainError):
    code = "unsupported_kind"


class BadRequest(ExplainError):
    code = "bad_request"


# --------------------------------------------------------------------------
# graph surgery -- pure numpy, importable without torch


def undirected_degree(graph: EncodedGraph) -> np.ndarray:
    """In-degree plus out-degree, per node.

    Exact rather than approximate: the builder emits every edge low id -> high
    id, so there is no reciprocal pair for this sum to double-count.
    """
    n = graph.n_nodes
    return (np.bincount(graph.src, minlength=n)
            + np.bincount(graph.dst, minlength=n)).astype(np.int64)


def out_degree(graph: EncodedGraph) -> np.ndarray:
    """How many edges leave each node."""
    return np.bincount(graph.src, minlength=graph.n_nodes).astype(np.int64)


def leaf_nodes(graph: EncodedGraph) -> np.ndarray:
    """Nodes of out-degree 0, ascending -- the last alert on every timeline.

    The same set `alertgraph.stats` counts as `n_leaves` (`stats.py:104`), and
    the same word for it on purpose.

    No longer what a walk may delete -- that is any node now (`all_nodes`) --
    but still the alerts whose deletion needs no rewiring.
    """
    return np.flatnonzero(out_degree(graph) == 0).astype(np.int64)


def all_nodes(graph: EncodedGraph) -> np.ndarray:
    """Every node, ascending -- with rewiring, any alert can be deleted."""
    return np.arange(graph.n_nodes, dtype=np.int64)


def n_pieces(graph: EncodedGraph) -> int:
    """Weakly connected components, by union-find over the edges read undirected."""
    parent = list(range(graph.n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pieces = graph.n_nodes
    for u, v in zip(graph.src.tolist(), graph.dst.tolist()):
        a, b = find(u), find(v)
        if a != b:
            parent[a] = b
            pieces -= 1
    return pieces


def splits_graph(graph: EncodedGraph, node: int) -> bool:
    """Would deleting `node`, rewiring included, leave more pieces than before?

    An alert graph is one weakly connected component by construction, so an
    edit that breaks it produces something the builder could never have
    emitted. Reported rather than forbidden. Compared against the graph's own
    count rather than against one, so a walk that split earlier does not flag
    every later step.
    """
    if graph.n_nodes <= 2:
        return False
    return n_pieces(apply_deletions(graph, [node])) > n_pieces(graph)


def surviving_ids(n_nodes: int, deleted: Iterable[int]) -> np.ndarray:
    """Original id of each row of the perturbed graph, in row order."""
    keep = np.ones(n_nodes, dtype=bool)
    for node in deleted:
        keep[node] = False
    return np.flatnonzero(keep).astype(np.int64)


_EDGE_SEGMENTS = {segment.name: segment for segment in edge_layout()}


def bridge_attr(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The edge A -> C that stands in for A -> B -> C once B is deleted.

    Read off the raw (unstandardised) layout `features.encode_edge` writes:
    the multi-hot segments are the union of both hops, so a bridge never
    carries an all-zero type vector no builder edge has; `dt` is the sum of the
    two, which is the true `ts[C] - ts[A]`; and the shared-value count is the
    smaller, since that is all the chain can vouch for end to end.
    """
    out = np.maximum(first, second).astype(np.float32)
    dt = _EDGE_SEGMENTS["log1p_dt"].offset
    out[dt] = np.log1p(np.expm1(float(first[dt])) + np.expm1(float(second[dt])))
    shared = _EDGE_SEGMENTS["log1p_n_shared_values"].offset
    out[shared] = min(first[shared], second[shared])
    return out


def apply_deletions(graph: EncodedGraph, deleted: Iterable[int]) -> EncodedGraph:
    """`graph` with those nodes deleted, in order, and its edges rewired.

    Deleting B removes every edge touching it and adds a bridge A -> C for each
    parent A and child C of B that are not already linked (`bridge_attr`).
    Node ids are addressed in `graph`'s own space, which is always the graph as
    the builder emitted it -- callers accumulate original ids and never
    renumber. Relative order survives, so the result still has every edge
    running low -> high, and its node rows are the surviving rows of `x` in the
    same order. Surviving edges keep their original array order and bridges
    follow, sorted by (src, dst); message passing sums over incident edges, so
    that ordering is not observable in an embedding.
    """
    order = list(dict.fromkeys(int(node) for node in deleted))
    n = graph.n_nodes
    for node in order:
        if not 0 <= node < n:
            raise BadRequest(f"node {node} is outside 0..{n - 1}", node=node, n_nodes=n)
    if len(order) >= n:
        raise EmptyGraph("that would delete every node", n_nodes=n)
    if not order:
        return graph

    # Adjacency both ways, edge -> row of `rows`. Rows past the original edge
    # count are bridges.
    rows = list(graph.edge_attr)
    children: dict[int, dict[int, int]] = {i: {} for i in range(n)}
    parents: dict[int, dict[int, int]] = {i: {} for i in range(n)}
    for k, (u, v) in enumerate(zip(graph.src.tolist(), graph.dst.tolist())):
        children[u][v] = k
        parents[v][u] = k
    for b in order:
        ins, outs = parents.pop(b), children.pop(b)
        for a in ins:
            del children[a][b]
        for c in outs:
            del parents[c][b]
        for a, into in ins.items():
            for c, out_of in outs.items():
                if c in children[a]:
                    continue
                rows.append(bridge_attr(rows[into], rows[out_of]))
                children[a][c] = parents[c][a] = len(rows) - 1

    keep = np.ones(n, dtype=bool)
    keep[order] = False
    renumber = np.full(n, -1, dtype=np.int64)
    renumber[keep] = np.arange(int(keep.sum()), dtype=np.int64)
    edges = [(k, u, v) for u, out in children.items() for v, k in out.items()]
    original = sorted(e for e in edges if e[0] < graph.n_edges)
    bridges = sorted((e for e in edges if e[0] >= graph.n_edges), key=lambda e: e[1:])
    kept = original + bridges
    edge_dim = graph.edge_attr.shape[1]
    return EncodedGraph(
        x=graph.x[keep],
        edge_attr=(np.stack([rows[k] for k, _, _ in kept]).astype(np.float32)
                   if kept else np.zeros((0, edge_dim), np.float32)),
        src=renumber[np.asarray([u for _, u, _ in kept], dtype=np.int64)],
        dst=renumber[np.asarray([v for _, _, v in kept], dtype=np.int64)],
        y=graph.y,
        graph_id=graph.graph_id,
        scenario=graph.scenario,
    )


# --------------------------------------------------------------------------
# the perturbation registry


@dataclass(frozen=True, slots=True)
class Edit:
    """One candidate single-node edit, addressed in original node ids."""

    kind: str
    node: int


# A perturbation sees the *current* (already perturbed) graph and returns the
# local node indices it may remove. `enumerate_edits` maps those back to
# original ids, so a perturbation never has to think about renumbering.
Perturbation = Callable[[EncodedGraph], np.ndarray]

# "delete_node" takes any alert and relinks around it; "delete_leaf" only takes
# an alert with no children, so a walk replays the incident strictly backwards.
PERTURBATIONS: dict[str, Perturbation] = {
    "delete_node": all_nodes,
    "delete_leaf": leaf_nodes,
}

DEFAULT_KINDS: tuple[str, ...] = ("delete_node",)


def enumerate_edits(
    graph: EncodedGraph,
    deleted: Iterable[int] = (),
    *,
    kinds: Sequence[str] = DEFAULT_KINDS,
) -> list[Edit]:
    """Every edit legal from `graph` minus `deleted`, in original ids."""
    for kind in kinds:
        if kind not in PERTURBATIONS:
            raise UnsupportedKind(f"no perturbation named {kind!r}",
                                  available=sorted(PERTURBATIONS))
    current = apply_deletions(graph, deleted)
    alive = surviving_ids(graph.n_nodes, sorted({int(d) for d in deleted}))
    if current.n_nodes <= 1:
        # Nothing left to take. Not an error: this is where a walk ends.
        return []
    out: list[Edit] = []
    for kind in kinds:
        for local in PERTURBATIONS[kind](current).tolist():
            out.append(Edit(kind, int(alive[local])))
    return out


# --------------------------------------------------------------------------
# a subject graph, lifted out of its pickle


@dataclass(slots=True)
class Subject:
    """One graph and the human-readable detail needed to draw it."""

    scenario: str
    graph_id: int
    label: str
    encoded: EncodedGraph
    nodes: list[dict]
    edges: list[dict]

    @classmethod
    def from_nx(cls, scenario: str, graph_id: int, graph) -> "Subject":
        encoded = encode_graph(graph)
        encoded.scenario = scenario
        stamps = [data["ts"] for _, data in graph.nodes(data=True)]
        t_start = min(stamps) if stamps else 0.0
        nodes = [
            {
                "node": int(node),
                "ts": float(data["ts"]),
                "offset": float(data["ts"] - t_start),
                "label": str(data.get("label", "")),
                "name": str(data.get("name", "")),
                "source": str(data.get("source", "")),
                "ids_type": str(data.get("ids_type", "")),
                "alert_uid": str(data.get("alert_uid", "")),
            }
            for node, data in sorted(graph.nodes(data=True))
        ]
        edges = [
            {
                "src": int(u),
                "dst": int(v),
                "dt": float(data.get("dt", 0.0)),
                "matched_types": sorted(str(t) for t in data.get("matched_types", ())),
                "matched_values": {
                    str(t): [str(x) for x in values]
                    for t, values in sorted(data.get("matched_values", {}).items())
                },
            }
            for u, v, data in sorted(graph.edges(data=True))
        ]
        return cls(scenario, int(graph_id), str(graph.graph.get("y", "unknown")),
                   encoded, nodes, edges)


def _malloc_trim() -> None:
    """Hand a dropped pickle's arena back to the OS.

    Unpickling one scenario is ~900 MB of small allocations; CPython frees them
    but glibc keeps the arena, so without this a worker that has opened two
    scenarios never falls back under a gigabyte. Best effort -- not glibc, no
    trim, no complaint.
    """
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # pragma: no cover - platform dependent
        pass


# --------------------------------------------------------------------------
# the corpus


@dataclass(slots=True)
class Corpus:
    """`gallery.npz` -- the labelled training graphs an answer is read off."""

    embeddings: np.ndarray
    labels: np.ndarray
    scenarios: np.ndarray
    graph_ids: np.ndarray
    n_nodes: np.ndarray
    n_edges: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "Corpus":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                embeddings=data[f"emb_{SPACE}"],
                labels=data["labels"],
                scenarios=data["scenarios"],
                graph_ids=data["graph_ids"],
                n_nodes=data["n_nodes"],
                n_edges=data["n_edges"],
            )

    @property
    def attacks(self) -> np.ndarray:
        return self.embeddings[self.labels != BENIGN]

    def classes(self) -> list[str]:
        return sorted({str(label) for label in self.labels.tolist()})


# --------------------------------------------------------------------------
# the session


class ExplainSession:
    """Model, feature stats and corpus loaded once; subject graphs on an LRU.

    Opening a scenario's pickle costs seconds and a gigabyte of transient
    memory, so nothing about a scenario is kept: the payload is unpickled, the
    one graph the request named is lifted out into numpy arrays and plain
    dicts, and the rest is dropped and trimmed. What the LRU holds is those
    extracted subjects, which are kilobytes each. Stepping within one subject
    therefore touches no disk at all; only choosing a new subject pays.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        space: str = SPACE,
        topk: int = evaluate.GALLERY_TOPK,
        cache_size: int = 16,
        preset: str | None = None,
    ) -> None:
        if space != SPACE:
            raise ValueError(
                f"only the {SPACE!r} space can be explained, not {space!r}: "
                "'untrained' would need the run's random initialisation "
                "reproduced rather than stored, and 'meanpool' has no model to "
                "push a perturbed graph through"
            )
        # Imported here rather than at module scope so the pure graph surgery
        # above stays usable without the optional `gen` extra.
        import torch

        from .model import build_model, default_device

        self._torch = torch
        self.run_dir = Path(run_dir)
        self.report = json.loads((self.run_dir / "report.json").read_text())
        self.topk = int(topk)
        self._cache_size = max(1, int(cache_size))
        self._subjects: dict[tuple[str, int], Subject] = {}
        self._n_graphs: dict[str, int] = {}
        self.preset = preset or self.report.get("dataset", {}).get("preset") or "minimal"

        state = torch.load(self.run_dir / "model.pt", map_location="cpu", weights_only=False)
        config = GenConfig.from_dict(state["config"])
        self.node_dim = int(state["node_dim"])
        self.edge_dim = int(state["edge_dim"])
        self.fingerprint = state.get("fingerprint")
        self._model = build_model(config.model, self.node_dim, self.edge_dim)
        self._model.load_state_dict(state["state_dict"])
        self._model.to(default_device()).eval()

        stats_path = self.run_dir / "feature_stats.npz"
        self._stats = FeatureStats.load(stats_path) if stats_path.exists() else None
        self.corpus = Corpus.load(self.run_dir / "gallery.npz")
        self.classes = self.corpus.classes()

        gallery = self.report.get("spaces", {}).get(SPACE, {}).get("gallery", {})
        self.best_k = _parse_k(gallery.get("knn", {}).get("best_k"))
        self.ks = tuple(sorted({1, self.best_k}))
        # Fitted once per worker: under a second on the full corpus, and every
        # state of every walk is then scored against the same radii.
        self.neighbourhoods = Neighbourhoods.fit(self.corpus.embeddings, self.corpus.labels)
        self._membership: dict | None = None

        # Every batch is padded with this: the vendored GMN encoder multiplies
        # an (n_edges x edge_dim) matrix, so a batch whose graphs are all
        # edgeless raises rather than returning anything. Deleting either alert
        # of a 2-node graph produces exactly that, and 2 nodes is the median graph
        # in this corpus. The pad's own row is dropped; its presence does not
        # move the others, because messages never cross a graph boundary.
        self._pad = EncodedGraph(
            x=np.zeros((2, self.node_dim), np.float32),
            edge_attr=np.zeros((1, self.edge_dim), np.float32),
            src=np.zeros(1, np.int64),
            dst=np.ones(1, np.int64),
            y=BENIGN,
        )

    # -- held-out split ----------------------------------------------------

    def membership(self) -> dict:
        """Every held-out graph against every region.

        The held-out split never changes under a worker, so it is scored once.
        """
        if self._membership is None:
            path = self.run_dir / "embeddings.npz"
            if not path.exists():
                raise BadRequest("this run has no held-out embeddings", path=str(path))
            self._membership = held_out_membership(
                self.run_dir, fitted=self.neighbourhoods, space=SPACE)
        return self._membership

    # -- sources ---------------------------------------------------------

    @property
    def sources(self) -> dict[str, str]:
        """Scenario name -> the build run's pickle, as `report.json` records it."""
        recorded = self.report.get("scenarios", {}).get("sources")
        if recorded:
            return {str(k): str(v) for k, v in recorded.items()}
        # A single-source run names no scenarios; its graphs carry "" instead.
        source = self.report.get("dataset", {}).get("source")
        return {"": str(source)} if source else {}

    def _scenario_path(self, scenario: str) -> Path:
        sources = self.sources
        if scenario not in sources:
            raise UnknownScenario(f"no scenario {scenario!r} in this run",
                                  available=sorted(sources))
        # The recorded paths are repo-relative ("reports/shared-fox/..."), so
        # they resolve against the reports tree's parent rather than the cwd --
        # the worker must not care where it was started from.
        path = Path(sources[scenario])
        return path if path.is_absolute() else self.run_dir.parent.parent / path

    # -- subjects --------------------------------------------------------

    def subject(self, scenario: str, graph_id: int) -> Subject:
        key = (scenario, int(graph_id))
        found = self._subjects.pop(key, None)
        if found is not None:
            self._subjects[key] = found  # refresh: evict least recently *used*
            return found
        found = self._load_subject(scenario, int(graph_id))
        self._subjects[key] = found
        while len(self._subjects) > self._cache_size:
            self._subjects.pop(next(iter(self._subjects)))
        return found

    def _load_subject(self, scenario: str, graph_id: int) -> Subject:
        path = self._scenario_path(scenario)
        payload = load_payload(path)
        graphs = payload["graphs"]
        self._n_graphs[scenario] = len(graphs)
        try:
            if not 0 <= graph_id < len(graphs):
                raise UnknownGraph(
                    f"{scenario} holds graphs 0..{len(graphs) - 1}, not {graph_id}",
                    scenario=scenario, n_graphs=len(graphs))
            return Subject.from_nx(scenario, graph_id, graphs[graph_id])
        finally:
            del payload, graphs
            gc.collect()
            _malloc_trim()

    # -- compute ---------------------------------------------------------

    def embed(self, graphs: Sequence[EncodedGraph]) -> np.ndarray:
        """Embed a family of graphs in one forward pass.

        One pass for the whole family on purpose: `embed_all` batches by node
        count, and a float32 matmul's summation order moves the last bits, so
        a parent and its children measured in separate batches could differ by
        ~1e-6 for no reason that is about the edit.
        """
        from .model import forward_graphs

        if not graphs:
            return np.zeros((0, 0), np.float32)
        scaled = [self._stats.apply(g) for g in graphs] if self._stats else list(graphs)
        with self._torch.no_grad():
            out = forward_graphs(self._model, [*scaled, self._pad]).cpu().numpy()
        return out[:-1]

    def corpus_row(self, scenario: str, graph_id: int) -> int | None:
        """The subject's own row in the corpus, if it was a training graph."""
        rows = np.flatnonzero((self.corpus.scenarios == scenario)
                              & (self.corpus.graph_ids == int(graph_id)))
        return int(rows[0]) if len(rows) else None

    def lookup(self, embeddings: np.ndarray, label: str,
               exclude_row: int | None = None) -> list[dict]:
        """What the labelled corpus says about each of these points.

        `evaluate.gallery_scan` is the same code, in the same float64 over the
        same float32 vectors, that produced the `gallery_*` columns in
        `embeddings.npz` -- so at zero deletions these numbers reproduce the
        run's own rather than approximate them.

        `exclude_row` is the subject's own corpus row. Only the neighbourhood
        test leaves it out: a graph is always inside a region it helped draw,
        at distance 0 from itself, which says nothing about the region.
        """
        labels = np.asarray([label] * len(embeddings))
        scan = evaluate.gallery_scan(
            embeddings, labels, self.corpus.embeddings, self.corpus.labels,
            ks=self.ks, topk=min(self.topk, len(self.corpus.labels)))
        attacks = self.corpus.attacks
        detection = (evaluate.detection_scores(embeddings, attacks, self.best_k)
                     if len(attacks) else np.full(len(embeddings), np.nan))
        position = {int(row): i for i, row in enumerate(scan.query_rows.tolist())}
        regions = self.neighbourhoods.assess(embeddings, label, exclude_row)

        out: list[dict] = []
        for row in range(len(embeddings)):
            per_class = {
                name: float(scan.nearest_per_class[row, i])
                for i, name in enumerate(scan.gallery_classes)
            }
            ordered = sorted(per_class.values())
            neighbour_labels = self.corpus.labels[scan.topk_index[row]]
            entry = {
                "predicted": {str(k): str(v[row]) for k, v in scan.predicted.items()},
                "nn_distance": float(scan.topk_distance[row, 0]),
                "class_distance": per_class,
                "own_class_distance": per_class.get(label),
                # How decided the verdict is: the gap to the runner-up class.
                "margin": float(ordered[1] - ordered[0]) if len(ordered) > 1 else None,
                "neighbour_agreement": float((neighbour_labels == label).mean()),
                "detection_score": _finite(detection[row]),
                "neighbourhood": regions[row],
                "neighbours": [
                    {
                        "row": int(gallery_row),
                        "distance": float(scan.topk_distance[row, i]),
                        "label": str(self.corpus.labels[gallery_row]),
                        "scenario": str(self.corpus.scenarios[gallery_row]),
                        "graph_id": int(self.corpus.graph_ids[gallery_row]),
                        "n_nodes": int(self.corpus.n_nodes[gallery_row]),
                        "n_edges": int(self.corpus.n_edges[gallery_row]),
                    }
                    for i, gallery_row in enumerate(scan.topk_index[row].tolist())
                ],
            }
            at = position.get(row)
            if at is not None:
                entry["retrieval"] = {
                    "ap": float(scan.query_ap[at]),
                    "p_at": {str(k): float(v[at]) for k, v in scan.query_p_at.items()},
                }
            out.append(entry)
        return out

    # -- the one call the protocol needs ---------------------------------

    def explain(
        self,
        scenario: str,
        graph_id: int,
        deleted: Iterable[int] = (),
        *,
        kinds: Sequence[str] = DEFAULT_KINDS,
        with_embeddings: bool = False,
        with_graph: bool = True,
    ) -> dict:
        """The current state of one walk, and every edit legal from it."""
        subject = self.subject(scenario, graph_id)
        deleted = _canonical(deleted, subject.encoded.n_nodes)
        self._check_walk(subject.encoded, deleted, kinds)

        current = apply_deletions(subject.encoded, deleted)
        edits = enumerate_edits(subject.encoded, deleted, kinds=kinds)
        children = [apply_deletions(subject.encoded, [*deleted, edit.node])
                    for edit in edits]

        embeddings = self.embed([current, *children])
        looks = self.lookup(embeddings, subject.label,
                            exclude_row=self.corpus_row(scenario, graph_id))
        parent, child_looks = looks[0], looks[1:]

        alive_ids = surviving_ids(subject.encoded.n_nodes, deleted)
        alive = set(alive_ids.tolist())
        # The children are already built, so a split is read off them rather
        # than by `splits_graph` rewiring each one a second time.
        pieces = n_pieces(current)
        legal = {edit.node for edit in edits}
        result = {
            "scenario": scenario,
            "graph_id": int(graph_id),
            "label": subject.label,
            "space": SPACE,
            "deleted": list(deleted),
            "kinds": list(kinds),
            "best_k": self.best_k,
            "classes": self.classes,
            "original_n_nodes": subject.encoded.n_nodes,
            "original_n_edges": subject.encoded.n_edges,
            "n_nodes": current.n_nodes,
            "n_edges": current.n_edges,
            # Below the builder's own min_size the graph is outside anything
            # the model was trained on; say so rather than let a caller guess.
            "below_min_size": current.n_nodes < 2,
            "terminal": not edits,
            "corpus_has_scenario": bool((self.corpus.scenarios == scenario).any()),
            "current": parent,
            "candidates": [
                {
                    "kind": edit.kind,
                    "node": edit.node,
                    "n_nodes": child.n_nodes,
                    "n_edges": child.n_edges,
                    "splits": n_pieces(child) > pieces,
                    "delta": _delta(parent, look, embeddings[0], embeddings[i + 1]),
                    **look,
                }
                for i, (edit, child, look) in enumerate(zip(edits, children, child_looks))
            ],
        }
        if with_graph:
            result["graph"] = {
                "nodes": [
                    {**node,
                     "deleted": node["node"] not in alive,
                     "removable": node["node"] in legal}
                    for node in subject.nodes
                ],
                # Every original edge, alive or not: an edge into a deleted
                # node is what lets the view draw it faint in place rather
                # than dropping it off the page.
                "edges": list(subject.edges),
                # The edges rewiring added, in original ids: live in the
                # current state but in no edge of the original graph.
                "bridges": _bridges(subject, current, alive_ids),
            }
        if with_embeddings:
            result["current"]["embedding"] = embeddings[0].tolist()
            for i, candidate in enumerate(result["candidates"]):
                candidate["embedding"] = embeddings[i + 1].tolist()
        return result

    def _check_walk(self, graph: EncodedGraph, deleted: tuple[int, ...],
                    kinds: Sequence[str]) -> None:
        """Every step of the path must have been legal when it was taken.

        Checked rather than trusted: `deleted` arrives from a URL, and a set
        that was never reachable by one-edit steps would silently describe a
        graph no walk could have produced.
        """
        taken: list[int] = []
        for node in deleted:
            legal = {edit.node for edit in enumerate_edits(graph, taken, kinds=kinds)}
            if node not in legal:
                raise IllegalEdit(
                    f"node {node} is not removable after deleting {taken}",
                    node=node, legal=sorted(legal), deleted=list(taken))
            taken.append(node)

    def close(self) -> None:
        self._subjects.clear()
        gc.collect()
        _malloc_trim()


def _bridges(subject: Subject, current: EncodedGraph, alive_ids: np.ndarray) -> list[dict]:
    original = {(edge["src"], edge["dst"]) for edge in subject.edges}
    ts = {node["node"]: node["ts"] for node in subject.nodes}
    out = []
    for u, v in zip(alive_ids[current.src].tolist(), alive_ids[current.dst].tolist()):
        if (u, v) not in original:
            out.append({"src": int(u), "dst": int(v), "dt": float(ts[v] - ts[u])})
    return out


def _parse_k(best_k) -> int:
    """`"knn5"` -> 5. The report names the variant, not the number."""
    digits = "".join(c for c in str(best_k or "") if c.isdigit())
    return int(digits) if digits else 1


def _finite(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _canonical(deleted: Iterable[int], n_nodes: int) -> tuple[int, ...]:
    """Validate and order a deletion path.

    Order is kept -- it is the walk the caller took, and the breadcrumb depends
    on it -- but a repeat is a client bug rather than a second deletion, and an
    id outside the graph is refused before any pickle is touched.
    """
    out: list[int] = []
    for raw in deleted:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise BadRequest(f"deleted ids must be integers, got {raw!r}", value=raw)
        node = int(raw)
        if not 0 <= node < n_nodes:
            raise BadRequest(f"node {node} is outside 0..{n_nodes - 1}",
                             node=node, n_nodes=n_nodes)
        if node in out:
            raise BadRequest(f"node {node} is deleted twice", node=node)
        out.append(node)
    return tuple(out)


def _delta(parent: dict, child: dict, parent_emb: np.ndarray,
           child_emb: np.ndarray) -> dict:
    """How this edit moved the graph, against the state it was applied to.

    The signed change in distance to a class is the attribution: negative means
    removing this alert pulls the graph *into* that class's neighbourhood, so
    the alert was holding it away; positive means the alert was holding it in.
    """
    def change(key: str):
        a, b = parent.get(key), child.get(key)
        return None if a is None or b is None else float(b - a)

    return {
        "moved": float(evaluate.pairwise_distances(
            child_emb[None, :], parent_emb[None, :])[0, 0]),
        "nn_distance": change("nn_distance"),
        "own_class_distance": change("own_class_distance"),
        "margin": change("margin"),
        "detection_score": change("detection_score"),
        "flipped": parent["predicted"] != child["predicted"],
        "class_distance": {
            name: float(value - parent["class_distance"][name])
            for name, value in child["class_distance"].items()
        },
        "neighbourhood": _region_delta(parent["neighbourhood"]["own"],
                                       child["neighbourhood"]["own"]),
    }


def _region_delta(parent: dict | None, child: dict | None) -> dict | None:
    """Whether this edit carries the graph out of (or back into) its class.

    "Out" is past the fringe: a step from inside to fringe is a warning the
    ratio already shows, not a crossing.
    """
    if parent is None or child is None:
        return None  # the subject's class has no region
    a, b = parent["ratio"], child["ratio"]
    return {
        "ratio": None if a is None or b is None else float(b - a),
        "zone": [parent["zone"], child["zone"]],
        "exits": parent["zone"] != "outside" and child["zone"] == "outside",
        "enters": parent["zone"] == "outside" and child["zone"] != "outside",
    }


# --------------------------------------------------------------------------
# the worker


def describe(session: ExplainSession) -> dict:
    """The handshake: everything a client needs before its first question."""
    corpus = session.corpus
    counts: dict[str, int] = {}
    for label in corpus.labels.tolist():
        counts[str(label)] = counts.get(str(label), 0) + 1
    return {
        "run_name": session.report.get("run_name"),
        "space": SPACE,
        "dim": int(corpus.embeddings.shape[1]),
        "node_dim": session.node_dim,
        "edge_dim": session.edge_dim,
        "fingerprint": session.fingerprint,
        "preset": session.preset,
        "best_k": session.best_k,
        "topk": session.topk,
        "kinds": sorted(PERTURBATIONS),
        "classes": session.classes,
        "neighbourhoods": session.neighbourhoods.to_dict(),
        "corpus": {
            "n": int(len(corpus.labels)),
            "n_attacks": int((corpus.labels != BENIGN).sum()),
            "class_counts": counts,
            "scenarios": sorted({str(s) for s in corpus.scenarios.tolist()}),
        },
        # Every scenario the run pooled, whether or not it reached the corpus.
        # A held-out scenario has no gallery rows at all, and explaining one of
        # its graphs against a corpus that never saw it is the whole point --
        # so the client is told, rather than left to infer a leak.
        "scenarios": {
            name: {"path": path,
                   "in_corpus": bool((corpus.scenarios == name).any())}
            for name, path in sorted(session.sources.items())
        },
    }


def handle(session: ExplainSession, request: dict) -> dict:
    """One request to one result. Raises `ExplainError` for anything refused."""
    op = request.get("op", "explain")
    if op == "hello":
        return describe(session)
    if op == "ping":
        return {"ok": True}
    if op == "neighbourhoods":
        # Every class's member rows: asked for once, not handshaken.
        return session.neighbourhoods.shapes()
    if op == "assess":
        # Points the caller already has vectors for -- a held-out graph, say --
        # scored against every region without embedding anything.
        label = request.get("label")
        if not isinstance(label, str):
            raise BadRequest("'label' must be a string", label=label)
        try:
            vectors = np.asarray(request.get("embeddings"), np.float64)
        except (TypeError, ValueError):
            raise BadRequest("'embeddings' must be a list of vectors") from None
        dim = session.corpus.embeddings.shape[1]
        if vectors.ndim != 2 or vectors.shape[1] != dim or not np.isfinite(vectors).all():
            raise BadRequest(f"'embeddings' must be finite rows of {dim} values",
                             shape=list(vectors.shape))
        return {"neighbourhood": session.neighbourhoods.assess(vectors, label)}
    if op == "membership":
        return session.membership()
    if op != "explain":
        raise BadRequest(f"unknown op {op!r}", op=op)

    scenario = request.get("scenario")
    if not isinstance(scenario, str):
        raise BadRequest("'scenario' must be a string", scenario=scenario)
    graph_id = request.get("graph_id")
    if isinstance(graph_id, bool) or not isinstance(graph_id, int):
        raise BadRequest("'graph_id' must be an integer", graph_id=graph_id)
    deleted = request.get("deleted") or []
    if not isinstance(deleted, list):
        raise BadRequest("'deleted' must be a list of node ids", deleted=deleted)
    kinds = request.get("kinds") or list(DEFAULT_KINDS)
    if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
        raise BadRequest("'kinds' must be a list of strings", kinds=kinds)
    return session.explain(
        scenario, graph_id, deleted, kinds=kinds,
        with_embeddings=bool(request.get("with_embeddings")),
        with_graph=request.get("with_graph", True) is not False,
    )


def serve(session: ExplainSession, stdin=None, stdout=None) -> int:
    """Answer JSON-lines requests until EOF.

    One compact object per line in, one per line out, `id` echoed so a caller
    can match them, responses in request order. Errors are values: a bad
    scenario or an illegal edit comes back as `ok: false` with a code, and the
    loop lives on -- a mistyped URL must not cost the next request a model
    reload. Tracebacks go to stderr, which is never parsed.
    """
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout

    for number, line in enumerate(stdin, start=1):
        line = line.strip()
        if not line:
            continue
        started = time.perf_counter()
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise BadRequest("a request must be a JSON object")
        except (ValueError, BadRequest) as exc:
            _write(stdout, {"id": None, "ok": False, "error": {
                "code": "bad_request", "message": str(exc), "detail": {"line": number}}})
            continue

        identifier = request.get("id")
        if request.get("op") == "close":
            _write(stdout, {"id": identifier, "ok": True, "result": {"closed": True}})
            break
        try:
            result = handle(session, request)
            _write(stdout, {"id": identifier, "ok": True,
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                            "result": result})
        except ExplainError as exc:
            _write(stdout, {"id": identifier, "ok": False, "error": {
                "code": exc.code, "message": str(exc), "detail": exc.detail}})
        except BrokenPipeError:  # pragma: no cover - the reader went away
            return 0
        except Exception as exc:  # noqa: BLE001 - the loop must outlive one bad request
            import traceback

            traceback.print_exc(file=sys.stderr)
            _write(stdout, {"id": identifier, "ok": False, "error": {
                "code": "internal", "message": str(exc),
                "detail": {"type": type(exc).__name__}}})

    session.close()
    return 0


def _write(stdout, payload: dict) -> None:
    stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    stdout.flush()

