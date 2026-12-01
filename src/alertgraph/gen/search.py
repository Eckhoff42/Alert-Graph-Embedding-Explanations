"""Greedy explanation search: walk a graph out of its own class, automatically.

The explorer lets a person delete alerts one at a time and watch the graph
move. This does the same walk unattended for every held-out attack graph that
starts *inside* its own class's kNN neighbourhood: at each step every legal
deletion is tried, and the one that pushes the graph furthest from its class
-- the largest own-class kNN ratio -- is taken. The walk stops when the graph
is past the fringe (ratio > 1 + tol), or when a budget runs out.

The path a walk takes is the explanation: the alerts that, removed in that
order, carry the graph out of its class. Pooled over a class, the walks say
which alerts hold that class together and how much of a graph has to go before
it stops looking like one.

Greedy is a heuristic, and every step records how decisive it was -- the
runner-up's gain and the median candidate's -- so a walk that won by a hair,
or one where any deletion would have done, can be told apart from one that
found the alert that mattered.
"""

from __future__ import annotations

import gc
from collections import Counter
from pathlib import Path

import numpy as np

from ..io import load_payload
from .config import BENIGN
from .explain import (
    SPACE,
    ExplainSession,
    Subject,
    _malloc_trim,
    apply_deletions,
    enumerate_edits,
    n_pieces,
    surviving_ids,
)
from .neighbourhood import zone

METHOD = "knn"
DEFAULT_MAX_FRAC = 0.5
DEFAULT_MIN_NODES = 2
STOPS = ("exit_fringe", "max_frac", "min_nodes", "exhausted")


def _finite(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def greedy_walk(session: ExplainSession, subject: Subject, *,
                max_frac: float = DEFAULT_MAX_FRAC, min_nodes: int = DEFAULT_MIN_NODES,
                exclude_row: int | None = None) -> dict:
    """One greedy walk out of `subject`'s own kNN region."""
    hoods = session.neighbourhoods
    classes = hoods.classes
    if subject.label not in hoods.regions:
        raise ValueError(f"{subject.label!r} has no kNN region")
    own = classes.index(subject.label)
    tol = hoods.tol
    graph = subject.encoded
    n0 = graph.n_nodes
    names = {node["node"]: node for node in subject.nodes}
    budget = deletion_budget(n0, max_frac, min_nodes)

    deleted: list[int] = []
    current = graph
    ratios = hoods.ratios(session.embed([current]), exclude_row)[0]
    start = float(ratios[own])
    steps: list[dict] = []
    exit_radius = 0 if start > 1.0 else None
    stop = None

    while True:
        ratio = float(ratios[own])
        if ratio > 1.0 + tol:
            stop = "exit_fringe"
            break
        if len(deleted) >= budget:
            stop = _budget_reason(len(deleted), n0, min_nodes)
            break
        edits = enumerate_edits(graph, deleted)
        if not edits:
            stop = "exhausted"
            break
        children = [apply_deletions(graph, [*deleted, edit.node]) for edit in edits]
        child_ratios = hoods.ratios(session.embed(children), exclude_row)
        own_after = child_ratios[:, own]
        # Largest ratio wins; ties to the lowest node id (edits come ascending).
        best = int(np.argmax(own_after))
        gains = own_after - ratio
        ranked = np.sort(gains)[::-1]
        pieces = n_pieces(current)

        node = edits[best].node
        deleted.append(node)
        current = children[best]
        ratios = child_ratios[best]
        after = float(ratios[own])
        if exit_radius is None and after > 1.0:
            exit_radius = len(deleted)
        alert = names.get(node, {})
        steps.append({
            "node": node,
            "name": alert.get("name", ""),
            "label": alert.get("label", ""),
            "source": alert.get("source", ""),
            "ratio": _finite(after),
            "zone": zone(after, tol),
            "gain": _finite(gains[best]),
            "runner_up_gain": _finite(ranked[1]) if len(ranked) > 1 else None,
            "median_gain": _finite(np.median(gains)),
            "n_candidates": len(edits),
            "inside": _inside(ratios, classes),
            "nearest_region": classes[int(np.argmin(ratios))],
            "splits": n_pieces(current) > pieces,
            "n_nodes": current.n_nodes,
        })

    final = float(ratios[own])
    return {
        "scenario": subject.scenario,
        "graph_id": subject.graph_id,
        "label": subject.label,
        "n_nodes": n0,
        "n_edges": graph.n_edges,
        "start_ratio": _finite(start),
        "final_ratio": _finite(final),
        "final_zone": zone(final, tol),
        "exit_radius_step": exit_radius,
        "exit_fringe_step": len(deleted) if stop == "exit_fringe" else None,
        "stop": stop,
        "n_deleted": len(deleted),
        "frac_removed": len(deleted) / n0,
        "deleted": deleted,
        "remaining": surviving_ids(n0, deleted).tolist(),
        "destination": _inside(ratios, classes),
        "steps": steps,
    }


def deletion_budget(n0: int, max_frac: float, min_nodes: int) -> int:
    """Deletions a walk may take: at most max_frac of the original alerts, and
    never fewer than min_nodes left behind."""
    return min(int(np.floor(max_frac * n0)), max(n0 - int(min_nodes), 0))


def _budget_reason(n_deleted: int, n0: int, min_nodes: int) -> str:
    """Which of the two limits stopped a walk that ran out of budget."""
    return "min_nodes" if n0 - n_deleted <= min_nodes else "max_frac"


def _inside(ratios: np.ndarray, classes: list[str]) -> list[str]:
    """Regions a point is inside, deepest first."""
    at = np.flatnonzero(ratios <= 1.0)
    return [classes[i] for i in at[np.argsort(ratios[at])]]


def load_subjects(session: ExplainSession, scenario: str,
                  graph_ids: list[int]) -> dict[int, Subject]:
    """Several graphs from one scenario, for one read of its pickle.

    `session.subject` reads the whole pickle per miss, which is fine for a
    person clicking but a gigabyte per graph for a sweep.
    """
    payload = load_payload(session._scenario_path(scenario))
    try:
        graphs = payload["graphs"]
        return {gid: Subject.from_nx(scenario, gid, graphs[gid]) for gid in graph_ids}
    finally:
        del payload
        gc.collect()
        _malloc_trim()


def starting_inside(session: ExplainSession) -> list[dict]:
    """Held-out attack graphs inside their own kNN region, as stored."""
    hoods = session.neighbourhoods
    with np.load(session.run_dir / "embeddings.npz", allow_pickle=False) as data:
        vectors = data[f"emb_{SPACE}"]
        labels = np.asarray([str(x) for x in data["labels"].tolist()])
        scenarios, graph_ids = data["scenarios"], data["graph_ids"]
    ratios = hoods.ratios(vectors)
    out = []
    for row in range(len(labels)):
        label = labels[row]
        if label == BENIGN or label not in hoods.regions:
            continue
        ratio = float(ratios[row, hoods.classes.index(label)])
        if ratio <= 1.0:
            out.append({"index": row, "scenario": str(scenarios[row]),
                        "graph_id": int(graph_ids[row]), "label": label,
                        "stored_ratio": ratio})
    return out


def search(session: ExplainSession, *, max_frac: float = DEFAULT_MAX_FRAC,
           min_nodes: int = DEFAULT_MIN_NODES, limit: int | None = None,
           progress=None) -> dict:
    """A greedy walk for every held-out graph that starts inside its class."""
    picked = starting_inside(session)
    if limit is not None and limit < len(picked):
        # Evenly spaced rather than the first N, which would all be one class.
        at = np.unique(np.linspace(0, len(picked) - 1, max(int(limit), 1)).round().astype(int))
        picked = [picked[i] for i in at]
    by_scenario: dict[str, list[dict]] = {}
    for entry in picked:
        by_scenario.setdefault(entry["scenario"], []).append(entry)

    task = progress.task("greedy walks", total=len(picked)) if progress else None
    walks = []
    for scenario, entries in sorted(by_scenario.items()):
        subjects = load_subjects(session, scenario, [e["graph_id"] for e in entries])
        for entry in entries:
            walk = greedy_walk(session, subjects[entry["graph_id"]], max_frac=max_frac,
                               min_nodes=min_nodes,
                               exclude_row=session.corpus_row(scenario, entry["graph_id"]))
            walk["index"] = entry["index"]
            walk["stored_ratio"] = entry["stored_ratio"]
            walks.append(walk)
            if task:
                task.update()
        del subjects
    if task:
        task.close()

    hoods = session.neighbourhoods
    return {
        "run": session.run_dir.name,
        "config": {"method": METHOD, "k": hoods.k, "q": hoods.q, "tol": hoods.tol,
                   "max_frac": max_frac, "min_nodes": min_nodes,
                   "selection": "held-out attack graphs inside their own region"},
        "summary": summarise_walks(walks),
        "walks": walks,
    }


def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summarise_walks(walks: list[dict], top: int = 5) -> dict:
    """Per class: how often and how quickly the greedy walk got out, and with what."""
    per_class: dict[str, list[dict]] = {}
    for walk in walks:
        per_class.setdefault(walk["label"], []).append(walk)

    def block(group: list[dict]) -> dict:
        radius = [w for w in group if w["exit_radius_step"] is not None]
        fringe = [w for w in group if w["exit_fringe_step"] is not None]
        deletions = Counter(s["name"] for w in group for s in w["steps"])
        first = Counter(w["steps"][0]["name"] for w in group if w["steps"])
        destinations = Counter(",".join(w["destination"]) or "none" for w in fringe)
        return {
            "n": len(group),
            "exit_radius": len(radius),
            "exit_fringe": len(fringe),
            "stops": {s: sum(w["stop"] == s for w in group) for s in STOPS},
            "median_steps_radius": _median(w["exit_radius_step"] for w in radius),
            "median_steps_fringe": _median(w["exit_fringe_step"] for w in fringe),
            "median_frac_radius": _median(w["exit_radius_step"] / w["n_nodes"] for w in radius),
            "median_frac_fringe": _median(w["exit_fringe_step"] / w["n_nodes"] for w in fringe),
            "median_n_nodes": _median(w["n_nodes"] for w in group),
            "destinations": dict(destinations.most_common()),
            "top_deleted": [{"name": n, "count": c} for n, c in deletions.most_common(top)],
            "top_first": [{"name": n, "count": c} for n, c in first.most_common(top)],
        }

    return {"all": block(walks),
            "classes": {name: block(group) for name, group in sorted(per_class.items())}}


def format_summary(result: dict) -> str:
    """The summary as a table for the terminal."""
    config = result["config"]
    lines = [f"greedy explanation search: {result['run']} "
             f"(kNN k={config['k']} q={config['q']} tol={config['tol']}, "
             f"max_frac={config['max_frac']}, min_nodes={config['min_nodes']})", "",
             "  class                      n  >radius  >fringe  steps(r)  steps(f)  "
             "frac(f)  stopped: frac / nodes / none left"]

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    summary = result["summary"]
    for name, c in [*summary["classes"].items(), ("ALL", summary["all"])]:
        stops = c["stops"]
        lines.append(
            f"  {name:<22} {c['n']:>5} {c['exit_radius']:>8} {c['exit_fringe']:>8}"
            f" {fmt(c['median_steps_radius'], '.1f'):>9} {fmt(c['median_steps_fringe'], '.1f'):>9}"
            f" {fmt(c['median_frac_fringe'], '.2f'):>8}  "
            f"{stops['max_frac']} / {stops['min_nodes']} / {stops['exhausted']}")
    lines += ["", "  most deleted alerts (first deletion), per class:"]
    for name, c in summary["classes"].items():
        first = ", ".join(f"{d['name']} x{d['count']}" for d in c["top_first"][:3]) or "-"
        lines.append(f"    {name:<22} {first}")
    return "\n".join(lines)


def write(result: dict, out: Path) -> None:
    import json

    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
