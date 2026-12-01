"""Statistics over a built graph set.

Answers the questions the pipeline is meant to answer: how many graphs were
created, how big they are, and what the per-label node counts of each graph
are -- plus enough context to see what the size filter threw away.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import networkx as nx
import numpy as np

from .builder import BuildDiagnostics
from .config import PROPERTY_TYPES, AlertGraphConfig
from .parsing import Alert

PERCENTILES = (1, 5, 25, 50, 75, 90, 95, 99)


class _Encoder(json.JSONEncoder):
    """Makes sets, Counters, numpy scalars and Paths serialisable, with sorted
    keys throughout so two runs produce identical JSON."""

    def default(self, o):
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if isinstance(o, Counter):
            return dict(sorted(o.items()))
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def distribution(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None, "std": None,
                **{f"p{p}": None for p in PERCENTILES}}
    arr = np.asarray(values, dtype=float)
    out = {
        "n": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }
    for p in PERCENTILES:
        out[f"p{p}"] = float(np.percentile(arr, p))
    return out


def property_coverage(alerts: Sequence[Alert], enabled: frozenset[str]) -> dict:
    n = len(alerts)
    out: dict[str, dict] = {}
    for ptype in PROPERTY_TYPES:
        counts: Counter = Counter()
        n_alerts = 0
        by_source: Counter = Counter()
        for alert in alerts:
            values = alert.props.get(ptype, frozenset())
            if values:
                n_alerts += 1
                by_source[alert.source] += 1
            counts.update(values)
        hubs = [(v, c / n) for v, c in counts.most_common() if n and c / n > 0.01]
        out[ptype] = {
            "enabled_in_preset": ptype in enabled,
            "n_alerts_with_value": n_alerts,
            "coverage": (n_alerts / n) if n else 0.0,
            "n_distinct_values": len(counts),
            "top_values": counts.most_common(20),
            "hub_values": hubs[:20],
            "by_source": dict(sorted(by_source.items())),
        }
    return out


def per_graph_rows(graphs: Sequence[nx.DiGraph], preset: str) -> list[dict]:
    """One row per graph, including the per-label node count for each graph."""
    rows: list[dict] = []
    all_labels = sorted({lbl for g in graphs for lbl in g.graph["label_counts"]})
    for graph in graphs:
        counts = graph.graph["label_counts"]
        n = graph.number_of_nodes()
        sources = Counter(d["source"] for _, d in graph.nodes(data=True))
        dts = [d["dt"] for _, _, d in graph.edges(data=True)]
        row = {
            "graph_id": graph.graph["graph_id"],
            "preset": preset,
            "n_nodes": n,
            "n_edges": graph.number_of_edges(),
            "density": nx.density(graph) if n > 1 else 0.0,
            "n_roots": sum(1 for x in graph.nodes if graph.in_degree(x) == 0),
            "n_leaves": sum(1 for x in graph.nodes if graph.out_degree(x) == 0),
            "longest_path_len": nx.dag_longest_path_length(graph) if n else 0,
            "t_start": graph.graph["t_start"],
            "t_end": graph.graph["t_end"],
            "duration_s": graph.graph["duration_s"],
            "y": graph.graph["y"],
            "n_distinct_labels": graph.graph["n_distinct_labels"],
            "purity": graph.graph["purity"],
            "y_purity": graph.graph["y_purity"],
            "n_wazuh": sources.get("wazuh", 0),
            "n_aminer": sources.get("aminer", 0),
            "mean_dt": float(np.mean(dts)) if dts else 0.0,
            "max_dt": float(np.max(dts)) if dts else 0.0,
            "label_counts_json": json.dumps(dict(sorted(counts.items()))),
        }
        for label in all_labels:
            row[f"label_{label}"] = counts.get(label, 0)
        rows.append(row)
    return rows


def compute_stats(
    graphs: Sequence[nx.DiGraph],
    alerts: Sequence[Alert],
    config: AlertGraphConfig,
    diag: BuildDiagnostics,
    preset: str,
) -> dict:
    n_alerts = len(alerts)
    node_counts = [g.number_of_nodes() for g in graphs]
    edge_counts = [g.number_of_edges() for g in graphs]

    graphs_per_label: Counter = Counter(g.graph["y"] for g in graphs)
    nodes_per_label: Counter = Counter()
    for graph in graphs:
        nodes_per_label.update(graph.graph["label_counts"])

    purities = [g.graph["purity"] for g in graphs]
    n_pure = sum(1 for p in purities if p >= 1.0)
    # Alert-level: with burst merge a node can stand for many alerts.
    retention = (diag.n_alerts_kept / n_alerts) if n_alerts else 0.0

    warnings: list[str] = []
    if retention < 0.05:
        warnings.append(
            f"node_retention={retention:.4f} -- the size filter discarded "
            f"{n_alerts - diag.n_alerts_kept} of {n_alerts} alerts. "
            "Levers: --oversize-policy split, --max-size, --time-cutoff."
        )
    lost_labels = sorted(set(diag.lost_label_counts) - set(nodes_per_label))
    if lost_labels:
        warnings.append(f"labels absent from every kept graph: {lost_labels}")

    return {
        "preset": preset,
        "enabled_types": sorted(config.property_types),
        "config": config.to_dict(),
        "property_coverage": property_coverage(alerts, config.property_types),
        "build": {
            "n_nodes": diag.n_nodes,
            "n_edges": diag.n_edges,
            "n_lookups": diag.n_lookups,
            "n_frontier_misses": diag.n_frontier_misses,
            "n_edges_suppressed_by_dt": diag.n_edges_suppressed_by_dt,
            "n_zero_property_alerts": diag.n_zero_property_alerts,
            "hub_keys": [{"type": t, "key": k, "n_alerts": n} for t, k, n in diag.hub_keys],
            "n_hub_key_matches_dropped": diag.n_hub_key_matches_dropped,
            "dt": distribution(diag.dt_values),
            "frac_zero_dt": (
                sum(1 for d in diag.dt_values if d == 0.0) / len(diag.dt_values)
                if diag.dt_values else 0.0
            ),
            "edge_type_combos": dict(sorted(diag.edge_type_combos.items())),
            "edges_per_type": dict(sorted(diag.edges_per_type.items())),
            "ip_origin_counts": dict(sorted(diag.ip_origin_counts.items())),
        },
        "components": {
            "n_total": diag.n_components,
            "size_distribution": distribution(diag.component_sizes),
            "n_dropped_small": diag.n_dropped_small,
            "n_dropped_oversize": diag.n_dropped_oversize,
            "dropped_oversize_sizes": sorted(diag.dropped_oversize_sizes, reverse=True),
            "n_split_sources": diag.n_split_sources,
            "n_split_pieces": diag.n_split_pieces,
            "n_kept": diag.n_kept,
            "n_nodes_kept": diag.n_nodes_kept,
            "n_alerts_kept": diag.n_alerts_kept,
            "n_alerts_lost": n_alerts - diag.n_alerts_kept,
            "node_retention": retention,
            "lost_label_counts": dict(sorted(diag.lost_label_counts.items())),
        },
        "graphs": {
            "n_graphs": len(graphs),
            "nodes": distribution(node_counts),
            "edges": distribution(edge_counts),
            "duration_s": distribution([g.graph["duration_s"] for g in graphs]),
            "node_size_histogram": dict(sorted(Counter(node_counts).items())),
        },
        "labels": {
            "graphs_per_label": dict(sorted(graphs_per_label.items())),
            "nodes_per_label": dict(sorted(nodes_per_label.items())),
            "purity": distribution(purities),
            "frac_pure": (n_pure / len(graphs)) if graphs else 0.0,
            "n_mixed_attack_graphs": sum(
                1 for g in graphs
                if len([k for k in g.graph["label_counts"] if k != "benign"]) >= 2
            ),
        },
        "warnings": warnings,
    }


def compare(reports: dict[str, dict]) -> dict:
    """Side-by-side headline numbers for the presets that were run."""
    keys = [
        ("n_graphs", lambda r: r["graphs"]["n_graphs"]),
        ("n_edges", lambda r: r["build"]["n_edges"]),
        ("median_nodes", lambda r: r["graphs"]["nodes"]["p50"]),
        ("max_nodes", lambda r: r["graphs"]["nodes"]["max"]),
        ("node_retention", lambda r: r["components"]["node_retention"]),
        ("frac_pure", lambda r: r["labels"]["frac_pure"]),
        ("n_dropped_oversize", lambda r: r["components"]["n_dropped_oversize"]),
    ]
    return {name: {preset: fn(rep) for preset, rep in reports.items()} for name, fn in keys}


def format_summary(reports: dict[str, dict], dataset: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"Alert graphs from {dataset['path']}")
    lines.append(
        f"  {dataset['n_parsed']} alerts parsed ({dataset['n_parse_errors']} errors), "
        f"{dataset['n_distinct_timestamps']} distinct timestamps, "
        f"{dataset['n_inversions_in_input']} ordering inversions"
    )
    lines.append("=" * 78)

    for preset, rep in reports.items():
        comp, gr, lab = rep["components"], rep["graphs"], rep["labels"]
        lines.append("")
        lines.append(f"[{preset}]  properties = {', '.join(rep['enabled_types'])}")
        lines.append(
            f"  build       : {rep['build']['n_nodes']} nodes, {rep['build']['n_edges']} edges "
            f"({rep['build']['n_edges_suppressed_by_dt']} suppressed by dt, "
            f"{rep['build']['frac_zero_dt']:.0%} of edges have dt=0)"
        )
        lines.append(
            f"  components  : {comp['n_total']} total -> {comp['n_kept']} kept "
            f"({comp['n_dropped_small']} too small, {comp['n_dropped_oversize']} oversize"
            + (f" {comp['dropped_oversize_sizes'][:5]}" if comp["dropped_oversize_sizes"] else "")
            + ")"
        )
        lines.append(
            f"  retention   : {comp['n_alerts_kept']}/{comp['n_alerts_kept'] + comp['n_alerts_lost']} "
            f"alerts ({comp['node_retention']:.2%}) kept"
        )
        nodes = gr["nodes"]
        if nodes["n"]:
            lines.append(
                f"  graph sizes : n={gr['n_graphs']} min={nodes['min']:.0f} "
                f"p50={nodes['p50']:.0f} p90={nodes['p90']:.0f} max={nodes['max']:.0f} "
                f"(edges p50={gr['edges']['p50']:.0f})"
            )
        else:
            lines.append("  graph sizes : no graphs kept")
        lines.append(f"  graphs/label: {lab['graphs_per_label']}")
        lines.append(f"  nodes/label : {lab['nodes_per_label']}")
        lines.append(
            f"  purity      : {lab['frac_pure']:.2%} of graphs single-label, "
            f"{lab['n_mixed_attack_graphs']} with >=2 attack labels"
        )
        if comp["lost_label_counts"]:
            lines.append(f"  discarded   : {comp['lost_label_counts']}")
        for warning in rep["warnings"]:
            lines.append(f"  WARNING     : {warning}")

    if len(reports) > 1:
        lines.append("")
        lines.append("-" * 78)
        presets = list(reports)
        header = "  {:<20}".format("metric") + "".join(f"{p:>16}" for p in presets)
        lines.append(header)
        for metric, values in compare(reports).items():
            row = "  {:<20}".format(metric)
            for preset in presets:
                value = values[preset]
                row += f"{value:>16.4f}" if isinstance(value, float) else f"{value:>16}"
            lines.append(row)
    lines.append("")
    return "\n".join(lines)


def write_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, cls=_Encoder, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_csv(rows: list[dict], path: Path) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    columns = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path
