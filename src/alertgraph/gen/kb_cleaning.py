"""Cleaning the knowledge base: delete alerts so the attack classes pull together.

The knowledge base is the embedded training attack graphs that every
neighbourhood is drawn around. If some of their alerts have nothing to do with
the attack, they blur the classes. This searches, with the GEN frozen, for the
deletions that most improve the classes' silhouette, and records exactly
what it took. Two objectives (`silhouette.py`): `mean`, the plain mean over
graphs, and `balanced`, the mean over classes of each class's mean -- under
`mean` a 3-graph class weighs 1% as much as dirb's 296 graphs, and the search
will happily wreck it to lift the big classes; under `balanced` it cannot.
A third objective, `dbcv` (`dbcv.py`), replaces the silhouette with
Density-Based Clustering Validation, which judges a class by the sparsest
part of its own density skeleton against its gap to the nearest other class.
All three are tracked whichever one is optimised.

One action deletes one alert from one training attack graph, with the same
rewiring every explanation search uses (`explain.apply_deletions`: parents are
bridged to children). A graph keeps at least `min_nodes` alerts and loses at
most `floor(max_removal_frac * n_original)`.

The search is a lazy greedy. Every legal deletion of every graph is embedded
once and cached with its distances to every graph (`CD`). Each step scores
*all* of them exactly -- the objective the KB would have after that one
deletion -- from the incremental state in `silhouette.py`, takes the best, and
re-embeds only the deletions of the one graph that changed. It stops when no
deletion improves the silhouette by more than `eps`; `continue_steps` keeps
going past that point to draw the rest of the curve.

Two random baselines bracket it. *Matched* replays the greedy's own sequence of
graphs but deletes a uniformly random alert of that graph each time, so every
graph loses exactly as many alerts as the greedy took from it. *Global* deletes
a uniformly random legal (graph, alert) pair each step, with the same budget.

    python -m alertgraph.gen.kb_cleaning reports/<gen-run> [--config cfg.toml]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from ..builder import annotate_graph
from ..io import load_payload
from .config import BENIGN
from .explain import (
    ExplainSession,
    Subject,
    _malloc_trim,
    apply_deletions,
    bridge_attr,
    enumerate_edits,
)
from .kb_metrics import (
    aggregate,
    ids_source,
    kb_metrics,
    light_metrics,
    removal_stats,
    rule_rows,
    strip_private,
)


OBJECTIVES = ("mean", "balanced", "dbcv")


@dataclass
class KBCleanConfig:
    # "mean" silhouette (over graphs), "balanced" silhouette (over classes),
    # or "dbcv" (Density-Based Clustering Validation).
    objective: str = "mean"
    eps: float = 1e-6
    min_nodes: int = 2
    max_removal_frac: float = 0.5
    continue_steps: int = 0
    seeds: int = 20
    seed: int = 0
    device: str = "auto"
    # Most graphs per forward pass. A family (a graph and all its deletions)
    # larger than this is split, which costs it the shared batch numerics.
    batch_size: int = 512
    # Candidates scored per block; CD is (K x N) float64.
    chunk_rows: int = 4096
    verify_every: int = 50
    metrics_every: int = 10
    run_id: str | None = None
    out: str = "results/kb_cleaning"
    # Stop after this many steps whatever the gain: for smoke tests only.
    max_steps: int | None = None
    plots: bool = True
    # DBCV candidates scored per batched Prim's pass.
    dbcv_chunk: int = 4096

    @classmethod
    def load(cls, path: str | Path) -> "KBCleanConfig":
        path = Path(path)
        if path.suffix == ".toml":
            import tomllib

            data = tomllib.loads(path.read_text())
        else:
            data = json.loads(path.read_text())
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {unknown}")
        return cls(**data)

    def validate(self) -> None:
        if not 0 < self.max_removal_frac <= 1:
            raise ValueError("max_removal_frac must be in (0, 1]")
        if self.min_nodes < 1:
            raise ValueError("min_nodes must be at least 1")
        if self.seeds < 0 or self.continue_steps < 0:
            raise ValueError("seeds and continue_steps must be >= 0")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")


def budget_for(n0: int, max_frac: float, min_nodes: int) -> int:
    """Deletions a graph of n0 alerts allows: the rule `search.greedy_walk` uses."""
    return min(int(np.floor(max_frac * n0)), max(n0 - int(min_nodes), 0))


# --------------------------------------------------------------------------
# the knowledge base


@dataclass(slots=True)
class KBGraph:
    """One training attack graph, with what is needed to log and rebuild it."""

    row: int  # its row in gallery.npz
    scenario: str
    graph_id: int
    label: str
    subject: Subject
    graph: object  # the nx.DiGraph as the builder emitted it
    alerts: np.ndarray  # alerts behind each node (a burst is many)
    labels: list[Counter]  # alert labels behind each node
    budget: int

    @property
    def n0(self) -> int:
        return self.subject.encoded.n_nodes

    @property
    def encoded(self):
        return self.subject.encoded


def load_kb(session: ExplainSession, config: KBCleanConfig, progress=None) -> tuple[list[KBGraph], dict]:
    """Every training attack graph, one pickle read per scenario.

    Returns the graphs in gallery-row order and the source payloads' metadata,
    which the cleaned graphs are saved with.
    """
    corpus = session.corpus
    rows = np.flatnonzero(corpus.labels != BENIGN)
    by_scenario: dict[str, list[int]] = {}
    for row in rows.tolist():
        by_scenario.setdefault(str(corpus.scenarios[row]), []).append(row)

    out: dict[int, KBGraph] = {}
    meta: dict | None = None
    task = progress.task("loading graphs", total=len(by_scenario)) if progress else None
    for scenario, picked in sorted(by_scenario.items()):
        payload = load_payload(session._scenario_path(scenario))
        try:
            graphs = payload["graphs"]
            here = {k: payload.get(k) for k in ("preset", "config", "node_feature_dim",
                                                 "node_feature_layout", "node_schema_fingerprint")}
            if meta is None:
                meta = here
            elif here["node_schema_fingerprint"] != meta["node_schema_fingerprint"]:
                raise ValueError(f"{scenario} was built with a different node schema")
            for row in picked:
                gid = int(corpus.graph_ids[row])
                graph = graphs[gid]
                subject = Subject.from_nx(scenario, gid, graph)
                if subject.label != str(corpus.labels[row]):
                    raise ValueError(f"{scenario}/{gid} is {subject.label!r} in its pickle "
                                     f"but {corpus.labels[row]!r} in the corpus")
                nodes = [graph.nodes[i] for i in range(graph.number_of_nodes())]
                out[row] = KBGraph(
                    row=row, scenario=scenario, graph_id=gid, label=subject.label,
                    subject=subject, graph=graph,
                    alerts=np.asarray([int(d.get("count", 1)) for d in nodes], np.int64),
                    labels=[Counter(d.get("label_counts") or {d["label"]: 1}) for d in nodes],
                    budget=budget_for(graph.number_of_nodes(), config.max_removal_frac,
                                      config.min_nodes),
                )
        finally:
            del payload
            gc.collect()
            _malloc_trim()
        if task:
            task.update()
    if task:
        task.close()
    return [out[row] for row in rows.tolist()], meta or {}


# --------------------------------------------------------------------------
# embedding


def embed_family(session: ExplainSession, kg: KBGraph, deleted: list[int],
                 batch_size: int, *, children: bool = True):
    """The current state and every legal next deletion, embedded together.

    One forward pass for the family, as `search.greedy_walk` does, so a graph
    and its candidates share batch numerics.
    """
    graph = kg.encoded
    current = apply_deletions(graph, deleted)
    nodes: list[int] = []
    family = [current]
    if children:
        nodes = [edit.node for edit in enumerate_edits(graph, deleted)]
        family += [apply_deletions(graph, [*deleted, node]) for node in nodes]
    parts = [session.embed(family[i:i + batch_size]) for i in range(0, len(family), batch_size)]
    out = np.concatenate(parts).astype(np.float64)
    return out[0], nodes, out[1:]


def _torch_device(config: KBCleanConfig):
    import torch

    from .model import default_device

    return torch.device(default_device() if config.device == "auto" else config.device)


# --------------------------------------------------------------------------
# the greedy search


@dataclass
class GreedyResult:
    Z0: np.ndarray
    Z_stop: np.ndarray
    Z_end: np.ndarray
    deleted_stop: list[list[int]]
    deleted_end: list[list[int]]
    steps: list[dict]
    curve: list[float]  # the objective, step by step
    class_curve: list[list[float]]
    t_stop: int
    stop_reason: str
    hood_curve: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    max_predicted_gap: float = 0.0
    max_reembed_drift: float = 0.0
    seconds: float = 0.0
    objective: str = "mean"
    curve_mean: list[float] = field(default_factory=list)
    curve_balanced: list[float] = field(default_factory=list)
    curve_dbcv: list[float] = field(default_factory=list)


def greedy_clean(session: ExplainSession, graphs: list[KBGraph], y: np.ndarray,
                 classes: list[str], config: KBCleanConfig, progress=None) -> GreedyResult:
    import torch

    from .dbcv import DBCVState
    from .silhouette import DTYPE, SilhouetteState, distances

    started = time.perf_counter()
    device = _torch_device(config)
    N = len(graphs)
    C = len(classes)

    # Fixed slots: graph g owns [offset[g], offset[g] + n0), enough for every
    # deletion of its original form; later families are always smaller.
    offsets = np.zeros(N, np.int64)
    caps = np.asarray([kg.n0 if kg.budget > 0 else 0 for kg in graphs], np.int64)
    offsets[1:] = np.cumsum(caps)[:-1]
    K = int(caps.sum())
    owner = torch.as_tensor(np.repeat(np.arange(N), caps), device=device)
    cand_node = np.full(K, -1, np.int64)
    cand_emb = torch.zeros((K, session.corpus.embeddings.shape[1]), dtype=DTYPE, device=device)
    valid = torch.zeros(K, dtype=torch.bool, device=device)

    deleted: list[list[int]] = [[] for _ in graphs]
    Z0 = np.zeros((N, session.corpus.embeddings.shape[1]))
    task = progress.task("embedding candidates", total=N) if progress else None
    for g, kg in enumerate(graphs):
        parent, nodes, emb = embed_family(session, kg, [], config.batch_size,
                                          children=kg.budget > 0)
        Z0[g] = parent
        if nodes:
            at = slice(int(offsets[g]), int(offsets[g]) + len(nodes))
            cand_node[at] = nodes
            cand_emb[at] = torch.as_tensor(emb, dtype=DTYPE, device=device)
            valid[at] = True
        if task:
            task.update()
    if task:
        task.close()

    # The silhouette is always tracked (its per-class means feed the curves);
    # DBCV too. `target` is whichever one is optimised.
    state = SilhouetteState(Z0, y, C, device=device,
                            objective=config.objective if config.objective != "dbcv" else "mean")
    density = DBCVState(Z0, y, C, device=device, chunk=config.dbcv_chunk)
    target = density if config.objective == "dbcv" else state
    CD = torch.empty((K, N), dtype=DTYPE, device=device)
    for start in range(0, K, config.chunk_rows):
        CD[start:start + config.chunk_rows] = distances(cand_emb[start:start + config.chunk_rows],
                                                        state.Z)

    mean = target.objective()
    curve = [mean]
    curve_mean = [state.mean()]
    curve_balanced = [state.balanced()]
    curve_dbcv = [density.objective()]
    class_curve = [state.per_class().cpu().tolist()]
    ref_tau = {k: v["tau"] for k, v in light_metrics(Z0, y, classes, {}).items()}
    hood_curve = [{"step": 0, "classes": light_metrics(Z0, y, classes, ref_tau)}]
    steps: list[dict] = []
    checks: list[dict] = []
    max_gap = drift = 0.0
    t, t_stop, stop_reason = 0, None, None
    snapshot = None
    total_budget = int(sum(kg.budget for kg in graphs))
    task = progress.task("greedy steps", total=total_budget) if progress else None

    def take_snapshot():
        return state.Z.cpu().numpy().copy(), [list(d) for d in deleted]

    while True:
        reason = None
        if config.max_steps is not None and t >= config.max_steps:
            reason = "max_steps"
        elif not bool(valid.any()):
            reason = "exhausted"
        if reason:
            if t_stop is None:
                t_stop, stop_reason, snapshot = t, reason, take_snapshot()
            break
        scores = target.score_candidates(owner, CD, valid, config.chunk_rows)
        best = int(torch.argmax(scores))  # ties: the lowest slot
        predicted = float(scores[best])
        gain = predicted - mean
        if t_stop is None and not gain > config.eps:
            t_stop, stop_reason, snapshot = t, "no_gain", take_snapshot()
            if config.continue_steps == 0:
                break
        if t_stop is not None and t >= t_stop + config.continue_steps:
            break

        g = int(owner[best])
        kg = graphs[g]
        node = int(cand_node[best])
        n_valid = int(valid.sum())
        z_new = cand_emb[best].clone()
        d_new = CD[best].clone()
        before = mean
        state.replace(g, z_new, d_new)
        density.replace(g, z_new, d_new)
        mean = target.objective()
        max_gap = max(max_gap, abs(mean - predicted))
        n_before = kg.n0 - len(deleted[g])
        deleted[g].append(node)
        t += 1

        # Lazy: only column g of CD moved, and only graph g's candidates are stale.
        CD[:, g] = distances(cand_emb, z_new[None, :])[:, 0]
        lo, hi = int(offsets[g]), int(offsets[g] + caps[g])
        valid[lo:hi] = False
        cand_node[lo:hi] = -1
        if len(deleted[g]) < kg.budget:
            parent, nodes, emb = embed_family(session, kg, deleted[g], config.batch_size)
            drift = max(drift, float(np.abs(parent - z_new.cpu().numpy()).max()))
            at = slice(lo, lo + len(nodes))
            cand_node[at] = nodes
            cand_emb[at] = torch.as_tensor(emb, dtype=DTYPE, device=device)
            CD[at] = distances(cand_emb[at], state.Z)
            valid[at] = True

        per_class = state.per_class().cpu().tolist()
        curve.append(mean)
        curve_mean.append(state.mean())
        curve_balanced.append(state.balanced())
        curve_dbcv.append(density.objective())
        class_curve.append(per_class)
        meta = kg.subject.nodes[node]
        counts = kg.labels[node]
        steps.append({
            "step": t,
            "phase": "improve" if t_stop is None else "continue",
            "scenario": kg.scenario,
            "graph_id": kg.graph_id,
            "row": kg.row,
            "class": kg.label,
            "node": node,
            "rule": meta["name"],
            "ids_source": ids_source(meta),
            "source": meta["source"],
            "ids_type": meta["ids_type"],
            "alerts": int(kg.alerts[node]),
            "node_label": meta["label"],
            "alert_labels": dict(sorted(counts.items())),
            "n_before": n_before,
            "n_after": n_before - 1,
            "removed_from_graph": len(deleted[g]),
            "budget": kg.budget,
            "silhouette_before": before,
            "silhouette_after": mean,
            "delta": mean - before,
            "silhouette_mean_after": curve_mean[-1],
            "silhouette_balanced_after": curve_balanced[-1],
            "dbcv_after": curve_dbcv[-1],
            "n_candidates": n_valid,
            "per_class": dict(zip(classes, per_class)),
        })
        if config.verify_every and t % config.verify_every == 0:
            checks.append({"step": t, **state.check(atol=1e-6), **density.check(atol=1e-9)})
        if config.metrics_every and t % config.metrics_every == 0:
            hood_curve.append({"step": t, "classes": light_metrics(
                state.Z.cpu().numpy(), y, classes, ref_tau)})
        if task:
            task.label = f"greedy s={mean:.4f} K={n_valid}"
            task.set(t)

    if task:
        task.close()
    checks.append({"step": t, "final": True, **state.check(atol=1e-6), **density.check(atol=1e-9)})
    if not hood_curve or hood_curve[-1]["step"] != t:
        hood_curve.append({"step": t, "classes": light_metrics(
            state.Z.cpu().numpy(), y, classes, ref_tau)})
    Z_stop, deleted_stop = snapshot
    return GreedyResult(
        Z0=Z0, Z_stop=Z_stop, Z_end=state.Z.cpu().numpy().copy(),
        deleted_stop=deleted_stop, deleted_end=[list(d) for d in deleted],
        steps=steps, curve=curve, class_curve=class_curve, t_stop=int(t_stop),
        stop_reason=stop_reason, hood_curve=hood_curve, checks=checks,
        max_predicted_gap=max_gap, max_reembed_drift=drift,
        seconds=time.perf_counter() - started, objective=config.objective,
        curve_mean=curve_mean, curve_balanced=curve_balanced, curve_dbcv=curve_dbcv,
    )


# --------------------------------------------------------------------------
# random baselines


BASELINES = ("matched", "global")


@dataclass
class BaselineResult:
    kind: str
    curves: np.ndarray  # (R, T + 1), the objective
    class_curves: np.ndarray  # (R, T + 1, C)
    Z_stop: list[np.ndarray]
    deleted_stop: list[list[list[int]]]
    curves_mean: np.ndarray | None = None
    curves_balanced: np.ndarray | None = None
    curves_dbcv: np.ndarray | None = None


def random_baseline(kind: str, session: ExplainSession, graphs: list[KBGraph], Z0: np.ndarray,
                    y: np.ndarray, n_classes: int, sequence: list[int], t_stop: int,
                    config: KBCleanConfig, progress=None) -> BaselineResult:
    """R seeds of random deletions, in lockstep so each step is one forward pass.

    `matched` deletes from the graph the greedy touched at that step; `global`
    from a graph drawn in proportion to its legal deletions (its current alert
    count), which is a uniform draw over every legal (graph, alert) pair.
    """
    from .dbcv import DBCVSeeds, DBCVState
    from .explain import surviving_ids
    from .silhouette import SilhouetteState

    R, T = int(config.seeds), len(sequence)
    device = _torch_device(config)
    kind_id = BASELINES.index(kind)
    rngs = [np.random.default_rng([config.seed, r, kind_id]) for r in range(R)]
    sil_objective = config.objective if config.objective != "dbcv" else "mean"
    states = [SilhouetteState(Z0, y, n_classes, device=device, objective=sil_objective)
              for _ in range(R)]
    # Every seed's DBCV, rebuilt together per class touched.
    density = DBCVSeeds(DBCVState(Z0, y, n_classes, device=device), R)
    curves_dbcv = np.zeros((R, T + 1))
    curves_dbcv[:, 0] = density.objective().cpu().numpy()
    deleted = [[[] for _ in graphs] for _ in range(R)]
    budgets = np.asarray([kg.budget for kg in graphs])
    n0 = np.asarray([kg.n0 for kg in graphs])
    curves = np.zeros((R, T + 1))
    curves_mean = np.zeros((R, T + 1))
    curves_balanced = np.zeros((R, T + 1))
    class_curves = np.zeros((R, T + 1, n_classes))
    for r, state in enumerate(states):
        curves[r, 0] = state.objective()
        curves_mean[r, 0] = state.mean()
        curves_balanced[r, 0] = state.balanced()
        class_curves[r, 0] = state.per_class().cpu().numpy()
    if config.objective == "dbcv":
        curves[:, 0] = curves_dbcv[:, 0]
    snapshot: tuple | None = None
    if t_stop == 0:
        snapshot = ([Z0.copy() for _ in range(R)], [[[] for _ in graphs] for _ in range(R)])

    task = progress.task(f"random ({kind})", total=T) if progress else None
    for t in range(T):
        picks, family = [], []
        for r in range(R):
            if kind == "matched":
                g = int(sequence[t])
            else:
                used = np.asarray([len(d) for d in deleted[r]])
                legal = np.flatnonzero(used < budgets)
                weights = (n0 - used)[legal].astype(np.float64)
                g = int(rngs[r].choice(legal, p=weights / weights.sum()))
            alive = surviving_ids(graphs[g].n0, deleted[r][g])
            node = int(rngs[r].choice(alive))
            deleted[r][g].append(node)
            picks.append(g)
            family.append(apply_deletions(graphs[g].encoded, deleted[r][g]))
        emb = np.concatenate([session.embed(family[i:i + config.batch_size])
                              for i in range(0, len(family), config.batch_size)])
        for r, (state, g) in enumerate(zip(states, picks)):
            state.replace(g, emb[r].astype(np.float64))
            curves[r, t + 1] = state.objective()
            curves_mean[r, t + 1] = state.mean()
            curves_balanced[r, t + 1] = state.balanced()
            class_curves[r, t + 1] = state.per_class().cpu().numpy()
        density.replace(picks, emb.astype(np.float64))
        curves_dbcv[:, t + 1] = density.objective().cpu().numpy()
        if config.objective == "dbcv":
            curves[:, t + 1] = curves_dbcv[:, t + 1]
        if t + 1 == t_stop:
            snapshot = ([s.Z.cpu().numpy().copy() for s in states],
                        [[list(d) for d in seed] for seed in deleted])
        if task:
            task.update()
    if task:
        task.close()
    for state in states:
        state.check(atol=1e-6, against_sklearn=False)
    return BaselineResult(kind, curves, class_curves, *snapshot,
                          curves_mean=curves_mean, curves_balanced=curves_balanced,
                          curves_dbcv=curves_dbcv)


# --------------------------------------------------------------------------
# cleaned graphs, in the builder's own format


def _bridge_edge(first: dict, second: dict) -> dict:
    """The nx edge A -> C standing in for A -> B -> C, as `bridge_attr` encodes it."""
    types = frozenset(first.get("matched_types", ())) | frozenset(second.get("matched_types", ()))
    values: dict = {}
    for side in (first, second):
        for key, vals in side.get("matched_values", {}).items():
            values.setdefault(key, set()).update(vals)
    return {
        "matched_types": types,
        "matched_values": {k: tuple(sorted(v)) for k, v in sorted(values.items())},
        "ip_origins": frozenset(first.get("ip_origins", ())) | frozenset(second.get("ip_origins", ())),
        "dt": float(first.get("dt", 0.0)) + float(second.get("dt", 0.0)),
        "n_shared_types": len(types),
        "n_shared_values": min(int(first.get("n_shared_values", 0)),
                               int(second.get("n_shared_values", 0))),
        "edge_attr": bridge_attr(np.asarray(first["edge_attr"]), np.asarray(second["edge_attr"])),
        "bridge": True,
    }


def cleaned_graph(kg: KBGraph, deleted: list[int]):
    """The builder's nx graph with `deleted` removed, rewired as `apply_deletions` does.

    Nodes are renumbered 0..m-1 (what `encode_graph` requires) and keep their
    original id in `orig_node`; bridges carry `bridge=True`. `y` stays the
    graph's class; the labels of the alerts that are left are recounted.
    """
    import networkx as nx

    H = kg.graph.copy()
    for b in deleted:
        ins = {a: dict(H.edges[a, b]) for a in H.predecessors(b)}
        outs = {c: dict(H.edges[b, c]) for c in H.successors(b)}
        H.remove_node(b)
        for a, into in ins.items():
            for c, out_of in outs.items():
                if not H.has_edge(a, c):  # an existing edge keeps its attributes
                    H.add_edge(a, c, **_bridge_edge(into, out_of))
    order = sorted(H.nodes)
    H = nx.relabel_nodes(H, {old: new for new, old in enumerate(order)}, copy=True)
    for new, old in enumerate(order):
        H.nodes[new]["orig_node"] = int(old)
    annotate_graph(H)
    H.graph["y_recomputed"] = H.graph["y"]
    H.graph["y"] = kg.label
    H.graph["graph_id"] = kg.graph_id
    H.graph["scenario"] = kg.scenario
    H.graph["source_graph_id"] = kg.graph_id
    H.graph["removed_nodes"] = [int(n) for n in deleted]
    H.graph["n_nodes_original"] = kg.n0
    return H


# --------------------------------------------------------------------------
# the whole experiment


def _git(repo: Path) -> dict:
    def call(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"commit": call("rev-parse", "HEAD") or None,
            "dirty": bool(call("status", "--porcelain"))}


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(run_dir: str | Path, config: KBCleanConfig, progress=None) -> tuple[dict, Path]:
    """Search, baselines, metrics and every output file. Returns (summary, out_dir)."""
    from . import kb_report

    config.validate()
    run_dir = Path(run_dir)
    if config.device != "auto":
        os.environ["ALERTGRAPH_DEVICE"] = config.device
    seed_everything(config.seed)
    started = time.time()
    run_id = config.run_id or f"{run_dir.name}__{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    out_dir = Path(config.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    session = ExplainSession(run_dir)
    try:
        graphs, payload_meta = load_kb(session, config, progress)
        classes = sorted({kg.label for kg in graphs})
        y = np.asarray([classes.index(kg.label) for kg in graphs])

        greedy = greedy_clean(session, graphs, y, classes, config, progress)
        row_of = {(kg.scenario, kg.graph_id): i for i, kg in enumerate(graphs)}
        sequence = [row_of[(s["scenario"], s["graph_id"])] for s in greedy.steps]
        baselines = {}
        if config.seeds > 0 and sequence:
            for kind in BASELINES:
                baselines[kind] = random_baseline(kind, session, graphs, greedy.Z0, y, len(classes),
                                                  sequence, greedy.t_stop, config, progress)

        n0 = np.asarray([kg.n0 for kg in graphs])

        def sizes(deleted):
            return n0 - np.asarray([len(d) for d in deleted])

        original = kb_metrics(greedy.Z0, y, classes, n0)
        ref_tau = {c: v.get("tau") for c, v in original["classes"].items()}
        cleaned = kb_metrics(greedy.Z_stop, y, classes, sizes(greedy.deleted_stop), ref_tau=ref_tau)
        seeds = {kind: [kb_metrics(Z, y, classes, sizes(d), ref_tau=ref_tau)
                        for Z, d in zip(b.Z_stop, b.deleted_stop)]
                 for kind, b in baselines.items()}

        # The cleaned graphs, re-encoded from the saved form, must embed where
        # the search left them.
        cleaned_nx = [cleaned_graph(kg, d) for kg, d in zip(graphs, greedy.deleted_stop)]
        roundtrip = _roundtrip(session, cleaned_nx, greedy.Z_stop, config.batch_size)
        gallery_gap = float(np.abs(greedy.Z0 - session.corpus.embeddings[
            [kg.row for kg in graphs]].astype(np.float64)).max())
        hoods = session.neighbourhoods
        knn = {"k": hoods.k, "q": hoods.q, "tol": hoods.tol}
    finally:
        session.close()

    rules, rule_lists = rule_rows(
        graphs, greedy.deleted_stop,
        baselines["matched"].deleted_stop if "matched" in baselines else [],
        baselines["global"].deleted_stop if "global" in baselines else [])
    removal = {"greedy": removal_stats(graphs, greedy.deleted_stop)}
    for kind, b in baselines.items():
        removal[kind] = aggregate([removal_stats(graphs, d) for d in b.deleted_stop])

    summary = {
        "run_id": run_id,
        "gen_run": run_dir.name,
        "classes": classes,
        "class_sizes": {c: int((y == i).sum()) for i, c in enumerate(classes)},
        "n_graphs": len(graphs),
        "n_nodes": int(n0.sum()),
        "n_alerts": int(sum(int(kg.alerts.sum()) for kg in graphs)),
        "n_reducible": int(sum(kg.budget > 0 for kg in graphs)),
        "total_budget": int(sum(kg.budget for kg in graphs)),
        "knn": knn,
        "objective": config.objective,
        "greedy": {
            "t_stop": greedy.t_stop,
            "stop_reason": greedy.stop_reason,
            "steps_taken": len(greedy.steps),
            "best_objective_seen": float(max(greedy.curve)),
            "seconds": greedy.seconds,
        },
        "metrics": {
            "original": strip_private(original),
            "greedy": strip_private(cleaned),
            **{kind: aggregate([strip_private(m) for m in ms]) for kind, ms in seeds.items()},
        },
        "removal": removal,
        "rules": rule_lists,
        "verification": {
            "checks": greedy.checks,
            "max_abs_gap": max((max(v for k, v in c.items() if k not in ("step", "final"))
                                for c in greedy.checks), default=0.0),
            "max_predicted_vs_applied": greedy.max_predicted_gap,
            "max_reembed_drift": greedy.max_reembed_drift,
            "gallery_vs_reembedded_max": gallery_gap,
            "cleaned_roundtrip_max": roundtrip,
            # The search's own DBCV at its optimum against the numpy reference.
            "dbcv_vs_reference": abs(greedy.curve_dbcv[greedy.t_stop]
                                     - (cleaned.get("dbcv") or 0.0)),
        },
    }
    config_record = {
        "config": asdict(config),
        "run_id": run_id,
        "gen_run": run_dir.name,
        "gen_run_path": str(run_dir.resolve()),
        "git": _git(Path(__file__).resolve().parents[3]),
        "python": sys.version.split()[0],
        "torch": __import__("torch").__version__,
        "device": str(_torch_device(config)),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "seconds": time.time() - started,
    }
    kb_report.write_all(out_dir, config=config_record, summary=summary, graphs=graphs,
                        classes=classes, y=y, greedy=greedy, baselines=baselines,
                        original=original, cleaned=cleaned, rules=rules,
                        cleaned_nx=cleaned_nx, payload_meta=payload_meta,
                        make_plots=config.plots)
    return summary, out_dir


def _roundtrip(session: ExplainSession, cleaned_nx: list, Z: np.ndarray, batch_size: int) -> float:
    from .data import encode_graph

    worst = 0.0
    for g, H in enumerate(cleaned_nx):
        encoded = encode_graph(H)
        z = session.embed([encoded])[0].astype(np.float64)
        worst = max(worst, float(np.abs(z - Z[g]).max()))
    if worst > 1e-4:
        raise AssertionError(f"cleaned graphs do not re-embed where the search left them "
                             f"(max |dz| = {worst:.2e})")
    return worst


# --------------------------------------------------------------------------
# command line


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("run", help="the gen-* run directory")
    parser.add_argument("--config", default=None, help="a .json or .toml file of the options below")
    parser.add_argument("--objective", choices=OBJECTIVES, default=None,
                        help="maximise the mean silhouette over graphs (mean), over "
                             "classes, each class's mean weighing the same (balanced), or "
                             "Density-Based Clustering Validation (dbcv)")
    parser.add_argument("--dbcv-chunk", type=int, default=None,
                        help="DBCV candidates scored per batched pass (4096)")
    parser.add_argument("--eps", type=float, default=None,
                        help="stop when the best deletion gains no more than this (1e-6)")
    parser.add_argument("--min-nodes", type=int, default=None,
                        help="never leave fewer alerts than this (2)")
    parser.add_argument("--max-removal-frac", type=float, default=None,
                        help="delete at most this share of a graph's original alerts (0.5)")
    parser.add_argument("--continue-steps", type=int, default=None,
                        help="keep taking the best deletion this many steps past the optimum (0)")
    parser.add_argument("--seeds", type=int, default=None, help="random-baseline seeds (20)")
    parser.add_argument("--seed", type=int, default=None, help="base random seed (0)")
    parser.add_argument("--device", default=None, help="torch device, or auto (auto)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="most graphs per forward pass (512)")
    parser.add_argument("--chunk-rows", type=int, default=None,
                        help="candidates scored per block (4096)")
    parser.add_argument("--verify-every", type=int, default=None,
                        help="check the incremental state against a recompute every N steps (50)")
    parser.add_argument("--metrics-every", type=int, default=None,
                        help="neighbourhood stats along the trajectory every N steps (10)")
    parser.add_argument("--run-id", default=None, help="default: <gen-run>__<UTC time>")
    parser.add_argument("--out", default=None, help="parent directory (results/kb_cleaning)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after N steps whatever the gain (smoke tests)")
    parser.add_argument("--no-plots", action="store_true", help="skip the PNG figures")
    parser.add_argument("--quiet", action="store_true", help="no progress bar")


def config_from_args(args) -> KBCleanConfig:
    config = KBCleanConfig.load(args.config) if args.config else KBCleanConfig()
    for f in fields(KBCleanConfig):
        value = getattr(args, f.name, None)
        if value is not None and f.name != "plots":
            setattr(config, f.name, value)
    if getattr(args, "no_plots", False):
        config.plots = False
    return config


def format_summary(summary: dict) -> str:
    m = summary["metrics"]

    def sil(entry, key="silhouette"):
        if entry is None:
            return "-"
        value = entry[key]
        return f"{value['mean']:.4f} ± {value['std']:.4f}" if isinstance(value, dict) else f"{value:.4f}"

    greedy = summary["removal"]["greedy"]
    lines = [
        f"kb cleaning: {summary['gen_run']} ({summary['n_graphs']} training attack graphs, "
        f"{summary['n_nodes']} nodes, {summary['n_alerts']} alerts)",
        f"  objective {summary['objective']}; stopped after {summary['greedy']['t_stop']} steps "
        f"({summary['greedy']['stop_reason']})",
        f"  silhouette  original {sil(m['original'])}   greedy {sil(m['greedy'])}"
        f"   matched {sil(m.get('matched'))}   global {sil(m.get('global'))}",
        f"  balanced    original {sil(m['original'], 'silhouette_balanced')}"
        f"   greedy {sil(m['greedy'], 'silhouette_balanced')}"
        f"   matched {sil(m.get('matched'), 'silhouette_balanced')}"
        f"   global {sil(m.get('global'), 'silhouette_balanced')}",
        f"  dbcv        original {sil(m['original'], 'dbcv')}   greedy {sil(m['greedy'], 'dbcv')}"
        f"   matched {sil(m.get('matched'), 'dbcv')}   global {sil(m.get('global'), 'dbcv')}",
        f"  removed {greedy['nodes']} nodes ({greedy['nodes_pct']:.1%}), {greedy['alerts']} alerts "
        f"({greedy['alerts_pct']:.1%}) from {greedy['graphs_touched']} graphs",
        "", "  class                     n   before    after   matched",
    ]
    for name in summary["classes"]:
        o = m["original"]["classes"][name]
        g = m["greedy"]["classes"][name]
        r = (m.get("matched") or {}).get("classes", {}).get(name, {}).get("silhouette")
        lines.append(f"  {name:<22} {o['n']:>4} {o['silhouette']:>8.4f} {g['silhouette']:>8.4f}"
                     f" {r['mean'] if r else float('nan'):>9.4f}")
    v = summary["verification"]
    lines += ["", f"  verification: max incremental gap {v['max_abs_gap']:.1e}, "
                  f"round trip {v['cleaned_roundtrip_max']:.1e}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m alertgraph.gen.kb_cleaning",
                                     description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    args = parser.parse_args(argv)
    return run_from_args(args)


def run_from_args(args) -> int:
    from ..progress import Progress

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists() or not (run_dir / "gallery.npz").exists():
        print(f"error: {run_dir} is not a gen run with a training corpus", file=sys.stderr)
        return 2
    try:
        config = config_from_args(args)
        config.validate()
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary, out_dir = run(run_dir, config, Progress(enabled=not args.quiet))
    print(format_summary(summary))
    print(f"\n  wrote {out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
