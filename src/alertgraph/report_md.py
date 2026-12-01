"""Renders a run as a self-contained Markdown report with embedded plots."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path


PLOT_CAPTIONS: tuple[tuple[str, str], ...] = (
    ("size_hist", "Sizes of the graphs that survived the filter, with the cutoffs marked."),
    ("component_ecdf", "All components **before** filtering — shows what the cutoffs cost."),
    ("labels", "Graphs and nodes per label."),
    ("nodes_vs_edges", "Nodes against edges, coloured by graph label."),
    ("dt_hist", "Time delta on each edge, against the linking cutoff."),
    ("edge_combos", "Which property types co-occur on an edge."),
)


def _fmt(value, spec: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return format(value, spec or ".2f")
    return f"{value:,}" if isinstance(value, int) else str(value)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return ["_(none)_", ""]
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    out.append("")
    return out


def _counter_table(counts: dict, label: str = "label") -> list[str]:
    rows = [[k, f"{v:,}"] for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    return _table([label, "count"], rows)


def _ts(value: float | None) -> str:
    if value is None:
        return "—"
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def _image(rel: str, caption: str) -> list[str]:
    alt = re.sub(r"[*`]", "", caption).rstrip(".")
    return [f"![{alt}]({rel})", f"*{caption}*", ""]


def render_markdown(
    result,
    run_dir: Path,
    plot_paths: Sequence[Path],
    *,
    run_name: str | None = None,
) -> str:
    """Build the Markdown report. Image links are relative to `run_dir`."""
    available = {p.name for p in plot_paths}
    dataset = result.dataset
    reports = result.reports
    presets = list(reports)
    name = run_name or run_dir.name

    lines: list[str] = []
    add = lines.append

    add(f"# Alert graph build — `{Path(dataset['path']).stem}`")
    add("")
    add(f"**Run** `{name}`  ")
    add(
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ} · "
        f"built in {result.elapsed_s:.1f} s · presets: {', '.join(f'`{p}`' for p in presets)}"
    )
    add("")
    add(
        "Each node is an alert; two alerts share a single directed edge when they share one or "
        "more timeline-defining properties within the linking window. Every graph is a DAG."
    )
    add("")

    # ---------------- contents -------------------------------------------
    add("## Contents")
    add("")
    add("- [Dataset](#dataset)")
    add("- [Configuration](#configuration)")
    if len(presets) > 1:
        add("- [Preset comparison](#preset-comparison)")
    add("- [Property coverage](#property-coverage)")
    add("- [Alert retention](#alert-retention)")
    for preset in presets:
        add(f"- [Preset `{preset}`](#preset-{preset})")
    add("- [Artifacts](#artifacts)")
    add("")

    # ---------------- dataset --------------------------------------------
    add("## Dataset")
    add("")
    lines.extend(_table(
        ["field", "value"],
        [
            ["path", f"`{dataset['path']}`"],
            ["alerts parsed", _fmt(dataset["n_parsed"])],
            ["parse errors", _fmt(dataset["n_parse_errors"])],
            ["time span", f"{_ts(dataset['t_start'])} → {_ts(dataset['t_end'])}"],
            ["distinct timestamps", _fmt(dataset["n_distinct_timestamps"])],
            ["ordering inversions in file", _fmt(dataset["n_inversions_in_input"])],
        ],
    ))
    node_labels: dict[str, int] = {}
    for alert in result.alerts:
        node_labels[alert.label] = node_labels.get(alert.label, 0) + 1
    add("Alert labels in the source file:")
    add("")
    lines.extend(_counter_table(node_labels))

    # ---------------- configuration --------------------------------------
    add("## Configuration")
    add("")
    cfg = reports[presets[0]]["config"]
    props = cfg["properties"]
    lines.extend(_table(
        ["setting", "value"],
        [
            ["linking window (`time_cutoff`)", f"{cfg['time_cutoff']} s"],
            ["size filter", f"{cfg['min_size']} ≤ nodes ≤ {cfg['max_size']}"],
            ["oversize policy", f"`{cfg['oversize_policy']}`"],
            ["IP origins used", ", ".join(f"`{o}`" for o in props["ip_origins"])],
            ["IP origin in timeline key", "yes" if props["ip_origin_in_key"] else "no (merged)"],
            ["domain blocklist", ", ".join(props["domain_blocklist"]) or "_(empty)_"],
            ["node vector width", _fmt(result.schema.feature_dim)],
        ],
    ))

    # ---------------- comparison -----------------------------------------
    if len(presets) > 1:
        from .stats import compare

        add("## Preset comparison")
        add("")
        comparison = compare(reports)
        rows = []
        for metric, values in comparison.items():
            row = [f"`{metric}`"]
            for preset in presets:
                value = values[preset]
                row.append(f"{value:.4f}" if isinstance(value, float) else _fmt(value))
            rows.append(row)
        lines.extend(_table(["metric", *(f"`{p}`" for p in presets)], rows))

    # ---------------- property coverage ----------------------------------
    add("## Property coverage")
    add("")
    add(
        "Extraction runs once for all six property types regardless of preset, so these "
        "numbers describe the data, not the build."
    )
    add("")
    coverage = reports[presets[0]]["property_coverage"]
    rows = []
    for ptype, info in coverage.items():
        used_by = [p for p in presets if reports[p]["property_coverage"][ptype]["enabled_in_preset"]]
        top = info["top_values"][0] if info["top_values"] else None
        rows.append([
            f"`{ptype}`",
            _fmt(info["n_alerts_with_value"]),
            _pct(info["coverage"]),
            _fmt(info["n_distinct_values"]),
            ", ".join(f"`{u}`" for u in used_by) or "—",
            f"`{top[0]}` ({top[1]:,})" if top else "—",
        ])
    lines.extend(_table(
        ["property", "alerts", "coverage", "distinct", "used by", "most common value"], rows
    ))
    if "property_coverage.png" in available:
        lines.extend(_image("plots/property_coverage.png",
                            "Fraction of alerts carrying each property type."))

    # ---------------- retention ------------------------------------------
    add("## Alert retention")
    add("")
    rows = []
    for preset in presets:
        comp = reports[preset]["components"]
        rows.append([
            f"`{preset}`",
            _fmt(comp["n_total"]),
            _fmt(comp["n_dropped_small"]),
            _fmt(comp["n_dropped_oversize"]),
            _fmt(comp["n_kept"]),
            _fmt(comp["n_nodes_kept"]),
            _pct(comp["node_retention"]),
        ])
    lines.extend(_table(
        ["preset", "components", "dropped <min", "dropped >max", "kept", "alerts kept", "retention"],
        rows,
    ))
    if "retention.png" in available:
        lines.extend(_image("plots/retention.png", "Alerts surviving each stage of the filter."))

    # ---------------- per preset -----------------------------------------
    for preset in presets:
        report = reports[preset]
        graphs = list(result.presets[preset].graphs)
        build, comp, gr, lab = (report["build"], report["components"],
                                report["graphs"], report["labels"])

        add(f"## Preset `{preset}`")
        add("")
        add(f"Timeline-defining properties: {', '.join(f'`{t}`' for t in report['enabled_types'])}")
        add("")

        for warning in report["warnings"]:
            add(f"> ⚠️ **{warning}**")
            add("")

        add("### Build")
        add("")
        lines.extend(_table(
            ["metric", "value"],
            [
                ["nodes", _fmt(build["n_nodes"])],
                ["edges", _fmt(build["n_edges"])],
                ["edges suppressed by the window", _fmt(build["n_edges_suppressed_by_dt"])],
                ["alerts with no usable property", _fmt(build["n_zero_property_alerts"])],
                ["edges with Δt = 0", _pct(build["frac_zero_dt"])],
                ["median edge Δt", _fmt(build["dt"]["p50"]) + " s"],
            ],
        ))

        add("### Graphs")
        add("")
        nodes, edges = gr["nodes"], gr["edges"]
        lines.extend(_table(
            ["metric", "min", "p50", "p90", "max", "mean"],
            [
                ["nodes", _fmt(nodes["min"], ".0f"), _fmt(nodes["p50"], ".0f"),
                 _fmt(nodes["p90"], ".0f"), _fmt(nodes["max"], ".0f"), _fmt(nodes["mean"], ".1f")],
                ["edges", _fmt(edges["min"], ".0f"), _fmt(edges["p50"], ".0f"),
                 _fmt(edges["p90"], ".0f"), _fmt(edges["max"], ".0f"), _fmt(edges["mean"], ".1f")],
            ],
        ))
        add(f"**{gr['n_graphs']:,} graphs** were created.")
        add("")

        add("### Labels")
        add("")
        add("Graph labels (majority non-benign rule):")
        add("")
        lines.extend(_counter_table(lab["graphs_per_label"], "graph label"))
        add("Node labels across all kept graphs:")
        add("")
        lines.extend(_counter_table(lab["nodes_per_label"], "node label"))
        add(
            f"{lab['frac_pure']:.1%} of graphs are single-label; "
            f"{lab['n_mixed_attack_graphs']:,} contain two or more attack labels."
        )
        add("")
        if comp["lost_label_counts"]:
            add("Alerts discarded by the size filter, by label:")
            add("")
            lines.extend(_counter_table(comp["lost_label_counts"], "discarded label"))

        add("### Per-graph label counts")
        add("")
        if graphs:
            biggest = sorted(graphs, key=lambda g: -g.number_of_nodes())[:15]
            rows = []
            for graph in biggest:
                counts = dict(sorted(graph.graph["label_counts"].items()))
                rows.append([
                    graph.graph["graph_id"],
                    graph.number_of_nodes(),
                    graph.number_of_edges(),
                    f"`{graph.graph['y']}`",
                    f"{graph.graph['purity']:.2f}",
                    f"{graph.graph['duration_s']:.1f} s",
                    ", ".join(f"{k}: {v}" for k, v in counts.items()),
                ])
            lines.extend(_table(
                ["graph", "nodes", "edges", "label", "purity", "span", "label counts"], rows
            ))
            if len(graphs) > len(biggest):
                add(f"Showing the {len(biggest)} largest of {len(graphs):,}; "
                    f"the full list is in [`graphs_{preset}.csv`](graphs_{preset}.csv).")
                add("")
        else:
            add("_No graphs survived the size filter._")
            add("")

        add("### Plots")
        add("")
        for stem, caption in PLOT_CAPTIONS:
            filename = f"{stem}_{preset}.png"
            if filename in available:
                lines.extend(_image(f"plots/{filename}", caption))

        by_id = {g.graph["graph_id"]: g for g in graphs}
        examples = sorted(
            n for n in available if n.startswith(f"example_{preset}_g") and n.endswith(".png")
        )
        if examples:
            add("### Example graphs")
            add("")
            add("Time runs left to right; node colour is the alert label and edge colour is the "
                "combination of properties that produced the link.")
            add("")
            for filename in examples:
                graph_id = int(filename[:-4].rsplit("_g", 1)[1])
                graph = by_id.get(graph_id)
                if graph is None:
                    caption = f"Graph {graph_id}"
                else:
                    counts = dict(sorted(graph.graph["label_counts"].items()))
                    caption = (
                        f"Graph {graph_id} — label `{graph.graph['y']}`, "
                        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
                        f"spanning {graph.graph['duration_s']:.1f} s "
                        f"({', '.join(f'{k}: {v}' for k, v in counts.items())})"
                    )
                lines.extend(_image(f"plots/{filename}", caption))

    # ---------------- artifacts ------------------------------------------
    add("## Artifacts")
    add("")
    rows = [
        ["[`report.json`](report.json)", "Every statistic in machine-readable form"],
        ["[`summary.txt`](summary.txt)", "The console summary for this run"],
        ["[`node_schema.json`](node_schema.json)", "Node vector layout and fitted vocabularies"],
    ]
    for preset in presets:
        rows.append([f"[`graphs_{preset}.csv`](graphs_{preset}.csv)",
                     f"One row per graph, with a `label_*` column per label (`{preset}`)"])
    rows.append(["`plots/`", f"{len(available)} figures"])
    lines.extend(_table(["file", "contents"], rows))

    return "\n".join(lines) + "\n"


def render_index(root: Path) -> str:
    """A chronological index of every run under `root`, newest first.

    Only directories that still hold a readable `report.json` are listed, so a
    deleted run disappears from the index on the next refresh.
    """
    import json

    from .naming import run_timestamp

    runs = []
    for report_path in sorted(root.glob("*/report.json")):
        try:
            payload = json.loads(report_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        presets = payload.get("presets", {})
        if not presets:
            continue
        name = report_path.parent.name
        stamp = run_timestamp(name)
        first = next(iter(presets.values()))
        runs.append({
            "name": name,
            # Prefer the timestamp in the directory name; fall back to mtime for
            # runs given an explicit --run-name.
            "sort_key": (stamp or datetime.fromtimestamp(report_path.stat().st_mtime)),
            "dataset": Path(payload["dataset"]["path"]).stem,
            "alerts": payload["dataset"]["n_parsed"],
            "policy": first["config"]["oversize_policy"],
            "cutoff": first["config"]["time_cutoff"],
            "sizes": f"{first['config']['min_size']}-{first['config']['max_size']}",
            "graphs": {p: r["graphs"]["n_graphs"] for p, r in presets.items()},
            "retention": max(r["components"]["node_retention"] for r in presets.values()),
        })
    runs.sort(key=lambda r: r["sort_key"], reverse=True)

    lines = ["# Alert graph runs", "",
             f"{len(runs)} run(s), newest first.", ""]
    rows = []
    for run in runs:
        rows.append([
            f"[`{run['name']}`]({run['name']}/report.md)",
            run["sort_key"].strftime("%Y-%m-%d %H:%M"),
            run["dataset"],
            f"{run['alerts']:,}",
            f"{run['cutoff']}s",
            run["sizes"],
            f"`{run['policy']}`",
            ", ".join(f"{p}: {n:,}" for p, n in sorted(run["graphs"].items())),
            f"{run['retention']:.1%}",
        ])
    lines.extend(_table(
        ["run", "when", "dataset", "alerts", "window", "sizes", "policy", "graphs", "retention"],
        rows,
    ))
    return "\n".join(lines) + "\n"
