"""Matplotlib figures for a built graph set.

matplotlib is imported lazily so the core pipeline runs without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import networkx as nx
import numpy as np

from .builder import BuildDiagnostics


PLOT_SPECS = ("size_hist", "component_ecdf", "labels", "nodes_vs_edges",
              "dt_hist", "edge_combos")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    _plt().close(fig)
    return path


def plot_size_hist(report: dict, path: Path) -> Path | None:
    sizes = report["graphs"]["node_size_histogram"]
    if not sizes:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([int(k) for k in sizes], list(sizes.values()), color="#3b6ea5")
    cfg = report["config"]
    ax.axvline(cfg["min_size"], color="#c44", ls="--", lw=1, label=f"min_size={cfg['min_size']}")
    ax.axvline(cfg["max_size"], color="#4a4", ls="--", lw=1, label=f"max_size={cfg['max_size']}")
    ax.set_yscale("log")
    ax.set_xlabel("nodes per graph")
    ax.set_ylabel("number of graphs (log)")
    ax.set_title(f"Kept graph sizes [{report['preset']}]")
    ax.legend()
    return _save(fig, path)


def plot_component_ecdf(diag: BuildDiagnostics, report: dict, path: Path) -> Path | None:
    """Pre-filter component sizes -- shows exactly what the size filter costs."""
    if not diag.component_sizes:
        return None
    plt = _plt()
    sizes = np.sort(np.asarray(diag.component_sizes, dtype=float))
    y = np.arange(1, sizes.size + 1) / sizes.size
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(sizes, y, where="post", color="#3b6ea5")
    cfg = report["config"]
    ax.axvline(cfg["min_size"], color="#c44", ls="--", lw=1, label=f"min_size={cfg['min_size']}")
    ax.axvline(cfg["max_size"], color="#4a4", ls="--", lw=1, label=f"max_size={cfg['max_size']}")
    ax.set_xscale("log")
    ax.set_xlabel("component size (log)")
    ax.set_ylabel("ECDF")
    ax.set_title(f"Component sizes before filtering [{report['preset']}]")
    ax.legend()
    return _save(fig, path)


def plot_labels_bar(report: dict, path: Path) -> Path | None:
    per_graph = report["labels"]["graphs_per_label"]
    per_node = report["labels"]["nodes_per_label"]
    if not per_graph:
        return None
    plt = _plt()
    labels = sorted(set(per_graph) | set(per_node))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, [per_graph.get(k, 0) for k in labels], 0.4, label="graphs", color="#3b6ea5")
    ax.bar(x + 0.2, [per_node.get(k, 0) for k in labels], 0.4, label="nodes", color="#e0a030")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("count (log)")
    ax.set_title(f"Label distribution [{report['preset']}]")
    ax.legend()
    return _save(fig, path)


def plot_nodes_vs_edges(graphs: Sequence[nx.DiGraph], report: dict, path: Path) -> Path | None:
    if not graphs:
        return None
    plt = _plt()
    labels = sorted({g.graph["y"] for g in graphs})
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, label in enumerate(labels):
        pts = [(g.number_of_nodes(), g.number_of_edges()) for g in graphs if g.graph["y"] == label]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, alpha=0.75,
                   color=cmap(i % 10), label=label)
    ax.set_xlabel("nodes")
    ax.set_ylabel("edges")
    ax.set_title(f"Nodes vs edges [{report['preset']}]")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_dt_hist(diag: BuildDiagnostics, report: dict, path: Path) -> Path | None:
    if not diag.dt_values:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(diag.dt_values, bins=40, color="#3b6ea5")
    ax.axvline(report["config"]["time_cutoff"], color="#c44", ls="--", lw=1, label="time_cutoff")
    ax.set_yscale("log")
    ax.set_xlabel("edge dt (s)")
    ax.set_ylabel("edges (log)")
    ax.set_title(f"Edge time deltas [{report['preset']}]")
    ax.legend()
    return _save(fig, path)


def plot_edge_type_combos(report: dict, path: Path) -> Path | None:
    combos = report["build"]["edge_type_combos"]
    if not combos:
        return None
    plt = _plt()
    items = sorted(combos.items(), key=lambda kv: kv[1])[-15:]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(items) + 1)))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#3b6ea5")
    ax.set_xscale("log")
    ax.set_xlabel("edges (log)")
    ax.set_title(f"Matched property-type combinations [{report['preset']}]")
    return _save(fig, path)


def plot_property_coverage(reports: dict[str, dict], path: Path) -> Path | None:
    if not reports:
        return None
    plt = _plt()
    first = next(iter(reports.values()))
    ptypes = list(first["property_coverage"])
    x = np.arange(len(ptypes))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, [first["property_coverage"][p]["coverage"] for p in ptypes], 0.6, color="#3b6ea5")
    for i, ptype in enumerate(ptypes):
        marks = [pre for pre, rep in reports.items()
                 if rep["property_coverage"][ptype]["enabled_in_preset"]]
        ax.text(i, 0.01, ",".join(marks), ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, ptypes, rotation=25, ha="right")
    ax.set_ylabel("fraction of alerts with >=1 value")
    ax.set_title("Property coverage (preset membership annotated)")
    return _save(fig, path)


def plot_retention(reports: dict[str, dict], path: Path) -> Path | None:
    if not reports:
        return None
    plt = _plt()
    presets = list(reports)
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / max(len(presets), 1)
    stages = ["total alerts", "in components >= min_size", "kept after max_size"]
    for i, preset in enumerate(presets):
        comp = reports[preset]["components"]
        kept = comp.get("n_alerts_kept", comp["n_nodes_kept"])
        total = kept + comp["n_alerts_lost"]
        dropped_big = sum(comp["dropped_oversize_sizes"])
        values = [total, kept + dropped_big, kept]
        ax.bar(np.arange(3) + i * width - 0.4, values, width, label=preset)
    ax.set_xticks(np.arange(3), stages, rotation=12)
    ax.set_yscale("log")
    ax.set_ylabel("alerts (log)")
    ax.set_title("Alert retention through the size filter")
    ax.legend()
    return _save(fig, path)


def draw_alert_graph(graph: nx.DiGraph, path: Path, max_nodes: int = 200) -> Path | None:
    """Timeline layout: x is time, y is a greedy lane, nodes coloured by alert
    label and edges by matched property-type combination."""
    if graph.number_of_nodes() > max_nodes or graph.number_of_nodes() == 0:
        return None
    plt = _plt()
    stamps = {n: d["ts"] for n, d in graph.nodes(data=True)}
    t0 = min(stamps.values())
    lanes: dict[int, int] = {}
    lane_end: list[float] = []
    for node in sorted(graph.nodes, key=lambda n: stamps[n]):
        for lane, end in enumerate(lane_end):
            if stamps[node] > end:
                lanes[node], lane_end[lane] = lane, stamps[node]
                break
        else:
            lanes[node] = len(lane_end)
            lane_end.append(stamps[node])
    pos = {n: (stamps[n] - t0, lanes[n]) for n in graph.nodes}

    labels = sorted({d["label"] for _, d in graph.nodes(data=True)})
    cmap = plt.get_cmap("tab10")
    colour = {lab: cmap(i % 10) for i, lab in enumerate(labels)}
    combos = sorted({"+".join(sorted(d["matched_types"])) for _, _, d in graph.edges(data=True)})
    ecmap = plt.get_cmap("Dark2")
    ecolour = {c: ecmap(i % 8) for i, c in enumerate(combos)}

    fig, ax = plt.subplots(figsize=(11, 5))
    nx.draw_networkx_edges(
        graph, pos, ax=ax, arrows=True, arrowsize=9, width=1.2, alpha=0.8,
        edge_color=[ecolour["+".join(sorted(d["matched_types"]))]
                    for _, _, d in graph.edges(data=True)],
    )
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=90,
        node_color=[colour[d["label"]] for _, d in graph.nodes(data=True)],
    )
    handles = [plt.Line2D([], [], marker="o", ls="", color=colour[k], label=k) for k in labels]
    handles += [plt.Line2D([], [], color=ecolour[c], label=c) for c in combos]
    ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper left")
    ax.set_xlabel("seconds since first alert in graph")
    ax.set_ylabel("lane")
    ax.set_title(
        f"graph {graph.graph['graph_id']} | y={graph.graph['y']} | "
        f"{graph.number_of_nodes()} nodes | {dict(sorted(graph.graph['label_counts'].items()))}"
    )
    return _save(fig, path)


def render_all(
    reports: dict[str, dict],
    graphs_by_preset: dict[str, Sequence[nx.DiGraph]],
    diags: dict[str, BuildDiagnostics],
    out_dir: Path,
    draw_examples: int = 3,
    *,
    progress=None,
) -> list[Path]:
    written: list[Path] = []
    # 6 standard figures plus the example drawings, per preset, plus 2 shared.
    n_expected = len(reports) * (len(PLOT_SPECS) + max(draw_examples, 0)) + 2
    task = progress.task("rendering plots", n_expected) if progress else None

    def keep(result: Path | None) -> None:
        if task is not None:
            task.update()
        if result is not None:
            written.append(result)

    plots_dir = out_dir / "plots"
    for preset, report in reports.items():
        graphs = list(graphs_by_preset[preset])
        diag = diags[preset]
        keep(plot_size_hist(report, plots_dir / f"size_hist_{preset}.png"))
        keep(plot_component_ecdf(diag, report, plots_dir / f"component_ecdf_{preset}.png"))
        keep(plot_labels_bar(report, plots_dir / f"labels_{preset}.png"))
        keep(plot_nodes_vs_edges(graphs, report, plots_dir / f"nodes_vs_edges_{preset}.png"))
        keep(plot_dt_hist(diag, report, plots_dir / f"dt_hist_{preset}.png"))
        keep(plot_edge_type_combos(report, plots_dir / f"edge_combos_{preset}.png"))
        for graph in sorted(graphs, key=lambda g: -g.number_of_nodes())[:draw_examples]:
            keep(draw_alert_graph(
                graph, plots_dir / f"example_{preset}_g{graph.graph['graph_id']}.png"
            ))
    keep(plot_property_coverage(reports, plots_dir / "property_coverage.png"))
    keep(plot_retention(reports, plots_dir / "retention.png"))
    if task is not None:
        task.close()
    return written
