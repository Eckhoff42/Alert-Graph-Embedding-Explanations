"""The changes to the knowledge base that move it least: `alertgraph explain-smallest`.

The other explanations ask which deletions move one graph furthest. This asks
the opposite question of the whole knowledge base at once: of every legal
single-alert deletion in every training attack graph, which ones leave the
graph's embedding where it was? An alert the model barely notices is one it
has learnt to ignore, and pooled over the attack classes the ranking says what
kinds of alert those are, and whether they are the attack's own alerts or
benign ones caught up in it. Benign graphs are left out: the knowledge base
is the attack classes, and benign is never asked to cluster.

One change is one deletion, with the rewiring every explanation uses
(`explain.apply_deletions`: parents are bridged to children), applied to the
graph as the builder emitted it. Its size is the Euclidean distance in the
trained space between the graph and the graph without that alert. A graph and
all its deletions are embedded in one forward pass, so the distance is about
the edit and not about float32 summation order. A graph of one alert has no
legal deletion and contributes nothing.
"""

from __future__ import annotations

import gc
import heapq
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
)

DEFAULT_TOP = 100
DEFAULT_BATCH_SIZE = 512
# A graph keeps at least this many alerts while the changes are replayed.
DEFAULT_MIN_NODES = 1
# Random orders the smallest-first curve is compared with, seeds seed..seed+n-1.
DEFAULT_RANDOM = 10
# Most points a silhouette curve is stored with, past its first `top` steps.
CURVE_POINTS = 2000
# Rebuild the silhouette state from scratch this often, dropping rounding.
RESYNC_EVERY = 20000
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def _alert(subject: Subject, graph, node: int, distance: float) -> dict:
    """One change as a row: the alert, the graph it is in, and how far it moved."""
    meta = subject.nodes[node]
    data = graph.nodes[node]
    encoded = subject.encoded
    labels = data.get("label_counts") or {}
    return {
        "distance": float(distance),
        "scenario": subject.scenario,
        "graph_id": subject.graph_id,
        "graph_label": subject.label,
        "n_nodes": encoded.n_nodes,
        "node": int(node),
        "name": meta["name"],
        "alert_label": meta["label"],
        # A burst node stands for many alerts, which need not share a label.
        "alert_labels": {str(k): int(v) for k, v in labels.items()} if len(labels) > 1 else None,
        "count": int(data.get("count", 1)),
        "source": meta["source"],
        "offset": meta["offset"],
        "in_degree": int((encoded.dst == node).sum()),
        "out_degree": int((encoded.src == node).sum()),
    }


class _Smallest:
    """The `top` smallest changes seen so far, and every distance for the summary."""

    def __init__(self, top: int) -> None:
        self.top = int(top)
        # A max-heap on distance, as (-distance, -row, -node, entry): the
        # largest kept change is on top, ties broken towards lower row and node.
        self._heap: list[tuple[float, int, int, dict]] = []
        self.distances: list[np.ndarray] = []
        self.by_class: dict[str, list[np.ndarray]] = {}
        self.benign_alerts: dict[str, int] = {}
        # Every graph and every change, for the silhouette replay: the graph
        # as encoded, its label and embedding, and (graph index, node) per change.
        self.graphs: list[tuple[int, str, object, np.ndarray]] = []
        self.owners: list[np.ndarray] = []
        self.nodes: list[np.ndarray] = []

    def threshold(self) -> float:
        return -self._heap[0][0] if len(self._heap) >= self.top else np.inf

    def add(self, row: int, subject: Subject, graph, nodes: list[int],
            distances: np.ndarray, alert_labels: np.ndarray, parent: np.ndarray) -> None:
        self.owners.append(np.full(len(nodes), len(self.graphs), np.int64))
        self.nodes.append(np.asarray(nodes, np.int64))
        self.graphs.append((row, subject.label, subject.encoded, parent))
        self.distances.append(distances)
        self.by_class.setdefault(subject.label, []).append(distances)
        self.benign_alerts[subject.label] = (self.benign_alerts.get(subject.label, 0)
                                             + int((alert_labels == BENIGN).sum()))
        if not self.top:
            return
        for i in np.flatnonzero(distances <= self.threshold()).tolist():
            key = (-float(distances[i]), -row, -nodes[i])
            if len(self._heap) >= self.top:
                if key <= self._heap[0][:3]:
                    continue
                heapq.heappop(self._heap)
            heapq.heappush(self._heap, (*key, _alert(subject, graph, nodes[i], distances[i])))

    def ranked(self) -> list[dict]:
        rows = [entry for *_, entry in sorted(self._heap, key=lambda h: h[:3], reverse=True)]
        for rank, entry in enumerate(rows, 1):
            entry["rank"] = rank
        return rows


def _quantiles(values: np.ndarray) -> dict[str, float] | None:
    if not len(values):
        return None
    at = np.quantile(values, QUANTILES)
    return {f"q{round(q * 100):02d}": float(v) for q, v in zip(QUANTILES, at)}


def smallest_changes(session: ExplainSession, *, top: int = DEFAULT_TOP,
                     batch_size: int = DEFAULT_BATCH_SIZE, curve: bool = True,
                     min_nodes: int = DEFAULT_MIN_NODES, seed: int = 0,
                     n_random: int = DEFAULT_RANDOM, device: str | None = None,
                     progress=None) -> dict:
    """Every single-alert deletion in the attack graphs of the knowledge base, smallest first."""
    corpus = session.corpus
    attacks = np.flatnonzero(corpus.labels != BENIGN)
    by_scenario: dict[str, list[int]] = {}
    for row in attacks.tolist():
        by_scenario.setdefault(str(corpus.scenarios[row]), []).append(row)
    best = _Smallest(top)
    n_graphs = n_changed = 0

    task = progress.task("knowledge-base graphs", total=len(attacks)) if progress else None
    for scenario, rows in sorted(by_scenario.items()):
        payload = load_payload(session._scenario_path(scenario))
        try:
            graphs = payload["graphs"]
            # Families are packed into one forward pass up to `batch_size`
            # graphs, and never split: a graph is always embedded beside its
            # own deletions.
            pending: list[tuple[int, Subject, object, list[int]]] = []
            family: list = []

            def flush() -> None:
                if not pending:
                    return
                out = session.embed(family).astype(np.float64)
                at = 0
                for row, subject, graph, nodes in pending:
                    here = out[at:at + 1 + len(nodes)]
                    at += 1 + len(nodes)
                    distances = np.linalg.norm(here[1:] - here[0], axis=1)
                    labels = np.asarray([subject.nodes[n]["label"] for n in nodes], dtype=object)
                    best.add(row, subject, graph, nodes, distances, labels, here[0])
                pending.clear()
                family.clear()

            for row in rows:
                gid = int(corpus.graph_ids[row])
                graph = graphs[gid]
                subject = Subject.from_nx(scenario, gid, graph)
                if subject.label != str(corpus.labels[row]):
                    raise ValueError(f"{scenario}/{gid} is {subject.label!r} in its pickle "
                                     f"but {corpus.labels[row]!r} in the corpus")
                n_graphs += 1
                nodes = [edit.node for edit in enumerate_edits(subject.encoded)]
                # A graph with no legal deletion is embedded all the same: it
                # still counts towards every class's silhouette.
                n_changed += bool(nodes)
                if family and len(family) + 1 + len(nodes) > batch_size:
                    flush()
                pending.append((row, subject, graph, nodes))
                family.append(subject.encoded)
                family.extend(apply_deletions(subject.encoded, [n]) for n in nodes)
                if task:
                    task.update()
            flush()
        finally:
            del payload
            gc.collect()
            _malloc_trim()
    if task:
        task.close()

    distances = np.concatenate(best.distances) if best.distances else np.zeros(0)
    rows = best.ranked()
    curves = None
    if curve and best.graphs:
        owners, nodes = np.concatenate(best.owners), np.concatenate(best.nodes)
        graph_rows = np.asarray([g[0] for g in best.graphs])
        # Smallest first, ties as the table breaks them: lower row, then node.
        order = np.lexsort((nodes, graph_rows[owners], distances))

        def replay(at: np.ndarray, label: str) -> dict:
            return silhouette_curve(session, best.graphs, owners[at], nodes[at],
                                    min_nodes=min_nodes, batch_size=batch_size, marks=top,
                                    device=device, progress=progress, label=label)

        first = replay(order, "smallest first")
        randoms = []
        for i in range(int(n_random)):
            shuffled = np.random.default_rng(seed + i).permutation(len(order))
            randoms.append({"seed": int(seed + i),
                            **replay(shuffled, f"random order {i + 1}/{n_random}")})
        curves = {
            "min_nodes": int(min_nodes),
            "seed": int(seed),
            "smallest_first": first,
            # Every curve has the same steps: they depend only on the number of
            # changes and `top`.
            "random_orders": randoms,
        }
    return {
        "run": session.run_dir.name,
        "config": {"space": SPACE, "metric": "euclidean", "change": "delete_node",
                   "top": int(top), "selection": "every training attack graph"},
        "silhouette": curves,
        "summary": {
            "n_graphs": n_graphs,
            "n_graphs_changed": n_changed,
            "n_changes": int(len(distances)),
            "distance": _quantiles(distances),
            "n_benign_alerts": sum(best.benign_alerts.values()),
            "classes": {label: {"n": int(sum(len(p) for p in parts)),
                                "n_benign_alerts": best.benign_alerts[label],
                                "distance": _quantiles(np.concatenate(parts)),
                                "n_top": sum(r["graph_label"] == label for r in rows),
                                "n_top_benign_alerts": sum(r["graph_label"] == label
                                                           and r["alert_label"] == BENIGN
                                                           for r in rows)}
                        for label, parts in sorted(best.by_class.items())},
        },
        "changes": rows,
    }


def silhouette_curve(session: ExplainSession, graphs: list, owners: np.ndarray,
                     nodes: np.ndarray, *, min_nodes: int = DEFAULT_MIN_NODES,
                     batch_size: int = DEFAULT_BATCH_SIZE, marks: int = DEFAULT_TOP,
                     device: str | None = None, progress=None, label: str = "") -> dict:
    """The mean silhouette of the attack graphs as these changes are applied, one by one.

    Change k deletes `nodes[k]` from graph `owners[k]` (an index into `graphs`,
    the (row, label, encoded, embedding) tuples of every attack graph), on top
    of every earlier change to that graph. A change that would leave the graph
    with fewer than `min_nodes` alerts is skipped and the curve stays where it
    was. Changes are re-embedded `batch_size` at a time, each graph in its
    state after its own change; the silhouette is then moved one change at a
    time. The curve keeps every one of its first `marks` steps and about
    `CURVE_POINTS` after that.
    """
    import torch

    from .model import default_device
    from .silhouette import SilhouetteState

    labels = [g[1] for g in graphs]
    classes = sorted(set(labels))
    y = np.asarray([classes.index(c) for c in labels])
    state = SilhouetteState(np.stack([g[3] for g in graphs]), y, len(classes),
                            device=torch.device(device or default_device()))
    n0 = np.asarray([g[2].n_nodes for g in graphs])
    deleted: list[list[int]] = [[] for _ in graphs]
    T = len(owners)
    stride = max(1, -(-(T - marks) // CURVE_POINTS))
    steps, values = [0], [state.mean()]
    start = values[0]
    applied = skipped = 0

    task = progress.task(f"silhouette, {label}", total=T) if progress else None
    for lo in range(0, T, batch_size):
        hi = min(lo + batch_size, T)
        planned: list[int | None] = []
        family = []
        for g, node in zip(owners[lo:hi].tolist(), nodes[lo:hi].tolist()):
            if n0[g] - len(deleted[g]) - 1 < min_nodes:
                planned.append(None)
                continue
            deleted[g].append(node)
            planned.append(g)
            family.append(apply_deletions(graphs[g][2], deleted[g]))
        embedded = session.embed(family).astype(np.float64) if family else None
        at = 0
        for k, g in enumerate(planned, lo + 1):
            if g is None:
                skipped += 1
            else:
                state.replace(g, embedded[at])
                at += 1
                applied += 1
                if applied % RESYNC_EVERY == 0:
                    state.resync()
            if k <= marks or k % stride == 0 or k == T:
                steps.append(k)
                values.append(state.mean())
        if task:
            task.update(hi - lo)
    if task:
        task.close()
    state.check(atol=1e-6, against_sklearn=False)
    return {
        "steps": steps,
        "silhouette": values,
        "start": start,
        "end": values[-1],
        "best": float(max(values)),
        "best_step": int(steps[int(np.argmax(values))]),
        "n_changes": T,
        "n_applied": applied,
        "n_skipped": skipped,
    }


def format_summary(result: dict) -> str:
    """The summary and the first few rows, for the terminal."""
    s = result["summary"]
    q = s["distance"] or {}
    lines = [f"smallest changes to the knowledge base: {result['run']} "
             f"({s['n_changes']:,} deletions over {s['n_graphs_changed']:,} of "
             f"{s['n_graphs']:,} attack graphs)",
             f"  distance: min {q.get('q00', 0):.3g}  median {q.get('q50', 0):.3g}  "
             f"max {q.get('q100', 0):.3g}", "",
             f"  in the top {len(result['changes'])}:"]
    lines += [f"    {label:<24} {c['n_top']:>5}  ({c['n_top_benign_alerts']} benign alerts)"
              for label, c in s["classes"].items() if c["n_top"]]
    curves = result.get("silhouette")
    if curves:
        c = curves["smallest_first"]
        lines.append(f"  silhouette, smallest first  {c['start']:.4f} -> {c['end']:.4f} "
                     f"after {c['n_applied']:,} changes "
                     f"(best {c['best']:.4f} at {c['best_step']:,})")
        ends = np.asarray([r["end"] for r in curves["random_orders"]])
        if len(ends):
            lines.append(f"  silhouette, {len(ends)} random orders  {c['start']:.4f} -> "
                         f"{ends.mean():.4f} ± {ends.std():.4f} (min {ends.min():.4f}, "
                         f"max {ends.max():.4f})")
    lines += ["", "  rank  distance  graph label           alert label           alert"]
    for r in result["changes"][:10]:
        lines.append(f"  {r['rank']:>4}  {r['distance']:8.2e}  {r['graph_label']:<20}  "
                     f"{r['alert_label']:<20}  {r['name']}")
    return "\n".join(lines)


def write(result: dict, out: Path) -> None:
    import json

    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
