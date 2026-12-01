"""The frontier alert-graph builder (the paper's Algorithm 1).

The graph starts empty. Alerts are processed in chronological order; each one
is checked against a dictionary mapping every timeline-defining property to the
most recent node holding it. Every match contributes to a single directed edge
from the matching node to the new node, and the new node then takes over as
head of the timeline for all of its properties.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import networkx as nx

from .config import PROPERTY_TYPES, AlertGraphConfig
from .parsing import Alert
from .properties import frontier_keys, key_origins, key_value

BENIGN = "benign"


@dataclass
class BuildDiagnostics:
    """Everything the stats layer needs that is only observable during the build."""

    n_nodes: int = 0
    n_edges: int = 0
    n_lookups: int = 0
    n_frontier_misses: int = 0
    n_edges_suppressed_by_dt: int = 0
    dt_values: list[float] = field(default_factory=list)
    edge_type_combos: Counter = field(default_factory=Counter)
    edges_per_type: Counter = field(default_factory=Counter)
    ip_origin_counts: Counter = field(default_factory=Counter)
    shared_value_counts: Counter = field(default_factory=Counter)
    component_sizes: list[int] = field(default_factory=list)
    n_components: int = 0
    n_dropped_small: int = 0
    n_dropped_oversize: int = 0
    dropped_oversize_sizes: list[int] = field(default_factory=list)
    n_split_sources: int = 0
    n_split_pieces: int = 0
    n_kept: int = 0
    n_nodes_kept: int = 0
    # Alerts behind the kept nodes; equals n_nodes_kept unless bursts merged.
    n_alerts_kept: int = 0
    n_zero_property_alerts: int = 0
    lost_label_counts: Counter = field(default_factory=Counter)
    # Keys `max_key_share` excluded from linking -- (ptype, key, n_alerts),
    # busiest first, capped so a run over a huge scenario doesn't carry every
    # blocked key back to the caller.
    hub_keys: list[tuple[str, str, int]] = field(default_factory=list)
    n_hub_key_matches_dropped: int = 0


def graph_label(labels: list[str] | Counter) -> str:
    """Majority non-benign label; `benign` only when every node is benign.

    Accepts a list of labels or a label multiset (a merged burst node carries
    one). Ties between non-benign labels are broken lexicographically so
    repeat runs are byte-identical.
    """
    counts = Counter(labels)
    non_benign = {k: v for k, v in counts.items() if k != BENIGN}
    if not non_benign:
        return BENIGN
    best = max(non_benign.values())
    return min(k for k, v in non_benign.items() if v == best)


def node_label_counts(data: dict) -> Counter:
    """Alert labels behind one node: its burst multiset, else its own label."""
    counts = data.get("label_counts")
    return counts if counts is not None else Counter({data["label"]: 1})


def annotate_graph(graph: nx.DiGraph) -> None:
    counts: Counter = Counter()
    for _, data in graph.nodes(data=True):
        counts.update(node_label_counts(data))
    label = graph_label(counts)
    total = sum(counts.values())
    graph.graph["y"] = label
    graph.graph["label_counts"] = counts
    graph.graph["n_distinct_labels"] = len(counts)
    graph.graph["purity"] = max(counts.values()) / total if total else 0.0
    graph.graph["y_purity"] = counts[label] / total if total else 0.0
    stamps = [data["ts"] for _, data in graph.nodes(data=True)]
    ends = [data.get("ts_end", data["ts"]) for _, data in graph.nodes(data=True)]
    graph.graph["t_start"] = min(stamps) if stamps else None
    graph.graph["t_end"] = max(ends) if ends else None
    graph.graph["duration_s"] = (max(ends) - min(stamps)) if stamps else 0.0


def build_monolithic(
    alerts: list[Alert], config: AlertGraphConfig, diag: BuildDiagnostics, *, progress=None
) -> nx.DiGraph:
    """One pass over the chronologically sorted stream.

    Lookup, edge flush and frontier update are kept in three distinct phases.
    Interleaving them (as the reference `networkx_poset.py` does) would make
    the result depend on dict iteration order when one value appears under two
    property types, and would let an alert become its own frontier head.
    """
    graph = nx.DiGraph()
    prop_cfg = config.properties
    enabled = [t for t in PROPERTY_TYPES if t in config.property_types]
    frontier: dict[tuple[str, str], int] = {}
    timestamps: list[float] = []
    label = f"linking [{config.preset_label()}]"

    # `max_key_share` needs every alert's keys before the main pass can start
    # (a key is only a hub in hindsight, once its total count is known), so
    # only *that* path precomputes and holds the full list. Left at 1.0 (the
    # default, no filter) the pass stays exactly as before: one alert's keys
    # computed, used and dropped per iteration, not 45k-400k of them held live
    # at once.
    hub_keys: frozenset[tuple[str, str]] = frozenset()
    all_keys: list[dict[str, list[str]]] | None = None
    if config.max_key_share < 1.0 and alerts:
        all_keys = [{t: frontier_keys(alert, t, prop_cfg) for t in enabled} for alert in alerts]
        counts: Counter[tuple[str, str]] = Counter()
        for keys_by_type in all_keys:
            for ptype, keys in keys_by_type.items():
                counts.update((ptype, key) for key in keys)
        cap = config.max_key_share * len(alerts)
        blocked = sorted(
            ((ptype, key, n) for (ptype, key), n in counts.items() if n > cap),
            key=lambda row: row[2], reverse=True,
        )
        hub_keys = frozenset((ptype, key) for ptype, key, _ in blocked)
        diag.hub_keys = blocked[:50]
        diag.n_hub_key_matches_dropped = sum(n for _, _, n in blocked)

    task = progress.task(label, len(alerts)) if progress else None

    for i, alert in enumerate(alerts):
        if task is not None:
            task.update()
        graph.add_node(
            i,
            alert_idx=alert.idx,
            alert_uid=alert.uid,
            ts=alert.timestamp,
            label=alert.label,
            source=alert.source,
            name=alert.name,
            ids_type=alert.ids_type,
        )
        if getattr(alert, "is_burst", False):
            graph.nodes[i].update(
                ts_end=alert.last_ts,
                count=alert.count,
                label_counts=Counter(alert.label_counts),
            )
        # dt is measured from the END of a burst, so a long burst still links
        # to whatever follows it. A plain alert's end is its timestamp.
        timestamps.append(getattr(alert, "last_ts", alert.timestamp))

        keys_by_type = all_keys[i] if all_keys is not None \
            else {t: frontier_keys(alert, t, prop_cfg) for t in enabled}
        if not any(keys_by_type.values()):
            diag.n_zero_property_alerts += 1

        # --- phase 1: lookup (never mutates the frontier) -------------------
        pending: dict[int, dict] = {}
        for ptype in enabled:
            for key in keys_by_type[ptype]:
                if (ptype, key) in hub_keys:
                    continue
                diag.n_lookups += 1
                head = frontier.get((ptype, key))
                if head is None:
                    diag.n_frontier_misses += 1
                    continue
                dt = alert.timestamp - timestamps[head]
                if dt > config.time_cutoff:
                    diag.n_edges_suppressed_by_dt += 1
                    continue
                acc = pending.setdefault(head, {"types": set(), "values": {}, "origins": set()})
                acc["types"].add(ptype)
                acc["values"].setdefault(ptype, set()).add(key_value(ptype, key))
                acc["origins"] |= key_origins(ptype, key)

        # --- phase 2: flush, exactly ONE edge per matching predecessor ------
        for head, acc in pending.items():
            dt = max(0.0, alert.timestamp - timestamps[head])
            n_values = sum(len(v) for v in acc["values"].values())
            types = frozenset(acc["types"])
            graph.add_edge(
                head,
                i,
                matched_types=types,
                matched_values={t: tuple(sorted(v)) for t, v in sorted(acc["values"].items())},
                ip_origins=frozenset(acc["origins"]),
                dt=dt,
                n_shared_types=len(types),
                n_shared_values=n_values,
            )
            diag.dt_values.append(dt)
            diag.edge_type_combos["+".join(sorted(types))] += 1
            for ptype in types:
                diag.edges_per_type[ptype] += 1
            for origin in acc["origins"]:
                diag.ip_origin_counts[origin] += 1
            diag.shared_value_counts[n_values] += 1

        # --- phase 3: the new node takes over every one of its timelines ----
        # This happens whether or not an edge was created, so a stale head is
        # replaced rather than left to link across an arbitrarily long gap.
        # A hub key is skipped here too: keeping the frontier pointed at *some*
        # node for it would just move the hub link one property-check later,
        # not remove it.
        for ptype in enabled:
            for key in keys_by_type[ptype]:
                if (ptype, key) in hub_keys:
                    continue
                frontier[(ptype, key)] = i

    if task is not None:
        task.close()
    diag.n_nodes = graph.number_of_nodes()
    diag.n_edges = graph.number_of_edges()
    return graph


def _even_chunks(nodes: list[int], size: int) -> list[list[int]]:
    return [nodes[i : i + size] for i in range(0, len(nodes), size)]


def _split_oversize(
    graph: nx.DiGraph, component: set[int], cutoff: float, config: AlertGraphConfig
) -> list[set[int]]:
    """Break an oversized component apart by progressively tightening dt.

    Terminates because the cutoff halves at each level and is floored; once the
    floor is reached (a block of tied timestamps cannot be separated by dt at
    all) it falls back to contiguous chronological chunking.
    """
    if len(component) <= config.max_size:
        return [component]
    next_cutoff = cutoff / 2.0
    if next_cutoff >= 0.5:
        sub = graph.subgraph(component)
        view = nx.subgraph_view(sub, filter_edge=lambda u, v: sub[u][v]["dt"] <= next_cutoff)
        pieces = [set(p) for p in nx.weakly_connected_components(view)]
        if len(pieces) > 1:
            return [p for piece in pieces for p in _split_oversize(graph, piece, next_cutoff, config)]
    nodes = sorted(component)
    return [set(chunk) for chunk in _even_chunks(nodes, config.max_size)]


def split_components(
    graph: nx.DiGraph, config: AlertGraphConfig, diag: BuildDiagnostics, *, progress=None
) -> list[nx.DiGraph]:
    components = [set(c) for c in nx.weakly_connected_components(graph)]
    diag.n_components = len(components)
    diag.component_sizes = sorted(len(c) for c in components)

    kept: list[set[int]] = []
    for component in components:
        size = len(component)
        if size < config.min_size:
            diag.n_dropped_small += 1
            continue
        if size <= config.max_size:
            kept.append(component)
            continue
        if config.oversize_policy == "drop":
            diag.n_dropped_oversize += 1
            diag.dropped_oversize_sizes.append(size)
            continue
        if config.oversize_policy == "keep":
            kept.append(component)
            continue
        diag.n_split_sources += 1
        pieces = _split_oversize(graph, component, config.time_cutoff, config)
        diag.n_split_pieces += len(pieces)
        kept.extend(p for p in pieces if len(p) >= config.min_size)

    kept_nodes = {n for component in kept for n in component}
    for node, data in graph.nodes(data=True):
        if node not in kept_nodes:
            diag.lost_label_counts.update(node_label_counts(data))

    out: list[nx.DiGraph] = []
    task = progress.task(f"assembling [{config.preset_label()}]", len(kept)) if progress else None
    # Order graphs by their earliest alert so ids are stable and chronological;
    # nx.weakly_connected_components makes no ordering guarantee.
    for graph_id, component in enumerate(sorted(kept, key=min)):
        nodes = sorted(component)
        remap = {old: new for new, old in enumerate(nodes)}
        sub = nx.relabel_nodes(graph.subgraph(nodes), remap, copy=True)
        sub.graph["graph_id"] = graph_id
        annotate_graph(sub)
        out.append(sub)
        if task is not None:
            task.update()

    if task is not None:
        task.close()

    diag.n_kept = len(out)
    diag.n_nodes_kept = sum(g.number_of_nodes() for g in out)
    diag.n_alerts_kept = sum(d.get("count", 1) for g in out for _, d in g.nodes(data=True))
    return out


def build_alert_graphs(
    alerts: list[Alert], config: AlertGraphConfig, *, progress=None
) -> tuple[list[nx.DiGraph], BuildDiagnostics]:
    """Build alert graphs from a chronologically sorted alert stream.

    Returns the kept graphs plus diagnostics. Every emitted graph is a DAG in
    which node id order is a valid topological order.
    """
    config.validate()
    diag = BuildDiagnostics()
    monolithic = build_monolithic(alerts, config, diag, progress=progress)
    graphs = split_components(monolithic, config, diag, progress=progress)
    return graphs, diag
