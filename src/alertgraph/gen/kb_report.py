"""Everything a knowledge-base cleaning run writes to `results/kb_cleaning/<run_id>/`.

    config.json       the resolved config, the gen run, the git commit
    summary.json      every metric: original vs greedy vs the random baselines
    steps.csv         the greedy trajectory, one row per deletion
    graphs.csv        one row per training attack graph
    rules.csv         removals by (class, rule, IDS source)
    ui.json           the bundle a viewer reads: summary, curves, PCA, tables
    plots/*.png       silhouette curves, per-class curves, removal histogram, PCA
    cleaned/          the cleaned graphs (builder pickle format) and their
                      embeddings in gallery.npz format

The results tables themselves are rendered from ui.json by a viewer.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..io import save_graphs

# Categorical colour slots (light mode), in its fixed order.
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
MARKERS = ("o", "s", "^", "D", "X")
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SERIES = {"greedy": SLOTS[0], "matched": SLOTS[1], "global": SLOTS[2]}
SERIES_LABEL = {"greedy": "greedy", "matched": "random (matched per graph)",
                "global": "random (global budget)"}


def _r(value, digits: int = 6):
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def write_all(out_dir: Path, *, config: dict, summary: dict, graphs, classes, y, greedy,
              baselines: dict, original: dict, cleaned: dict, rules: list[dict],
              cleaned_nx: list, payload_meta: dict, make_plots: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _json(out_dir / "config.json", config)
    _json(out_dir / "summary.json", summary)
    steps = write_steps(out_dir / "steps.csv", greedy.steps, classes)
    graph_rows = graph_table(graphs, greedy, original, cleaned)
    _csv(out_dir / "graphs.csv", graph_rows)
    _csv(out_dir / "rules.csv", rules)
    write_cleaned(out_dir / "cleaned", graphs, cleaned_nx, greedy.Z_stop, payload_meta)

    curves = curve_bundle(greedy, baselines, classes)
    pca = pca_bundle(greedy, graphs, classes, y)
    _json(out_dir / "ui.json", {
        "config": config,
        "summary": summary,
        "curves": curves,
        "pca": pca,
        "graphs": graph_rows,
        "steps": [{k: v for k, v in row.items() if not k.startswith("sil_")} for row in steps],
        "rules": rules,
    })
    if make_plots:
        plot_all(out_dir / "plots", curves, classes, graph_rows, pca, greedy.t_stop)


def _json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False, default=_default))


def _default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _r(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialise {type(value).__name__}")


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})


def _cell(value):
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    if isinstance(value, dict):
        return ";".join(f"{k}:{v}" for k, v in value.items())
    if isinstance(value, float):
        return "" if not np.isfinite(value) else repr(round(value, 8))
    return value


def write_steps(path: Path, steps: list[dict], classes: list[str]) -> list[dict]:
    rows = []
    for step in steps:
        row = {k: v for k, v in step.items() if k != "per_class"}
        for name in classes:
            row[f"sil_{name}"] = step["per_class"][name]
        rows.append(row)
    _csv(path, rows)
    return rows


def graph_table(graphs, greedy, original: dict, cleaned: dict) -> list[dict]:
    before, after = original["_graphs"], cleaned["_graphs"]
    rows = []
    for g, kg in enumerate(graphs):
        gone = greedy.deleted_stop[g]
        alerts0 = int(kg.alerts.sum())
        alerts_gone = int(kg.alerts[gone].sum()) if gone else 0
        rows.append({
            "scenario": kg.scenario,
            "graph_id": kg.graph_id,
            "row": kg.row,
            "class": kg.label,
            "n_nodes_orig": kg.n0,
            "n_alerts_orig": alerts0,
            "n_nodes_final": kg.n0 - len(gone),
            "n_alerts_final": alerts0 - alerts_gone,
            "nodes_removed": len(gone),
            "nodes_removed_pct": _r(len(gone) / kg.n0),
            "alerts_removed": alerts_gone,
            "alerts_removed_pct": _r(alerts_gone / alerts0) if alerts0 else None,
            "budget": kg.budget,
            "hit_budget": bool(kg.budget and len(gone) >= kg.budget),
            "removed_nodes": [int(n) for n in gone],
            "silhouette_before": _r(before["silhouette"][g]),
            "silhouette_after": _r(after["silhouette"][g]),
            "ratio_before": _r(before["own_ratio"][g]),
            "ratio_after": _r(after["own_ratio"][g]),
            "status_before": before["zone"][g],
            "status_after": after["zone"][g],
        })
    return rows


def write_cleaned(out: Path, graphs, cleaned_nx: list, Z: np.ndarray, meta: dict) -> None:
    """The cleaned KB, loadable like any build run's graphs and any gen run's corpus."""
    out.mkdir(parents=True, exist_ok=True)
    preset = meta.get("preset") or "cleaned"
    save_graphs(cleaned_nx, out / f"graphs_{preset}.pkl.gz", preset=preset,
                config=meta.get("config"), node_feature_dim=meta.get("node_feature_dim"),
                node_feature_layout=meta.get("node_feature_layout"),
                node_schema_fingerprint=meta.get("node_schema_fingerprint"))
    np.savez_compressed(
        out / "gallery.npz",
        labels=np.asarray([kg.label for kg in graphs]),
        scenarios=np.asarray([kg.scenario for kg in graphs]),
        graph_ids=np.asarray([kg.graph_id for kg in graphs], np.int64),
        n_nodes=np.asarray([H.number_of_nodes() for H in cleaned_nx], np.int64),
        n_edges=np.asarray([H.number_of_edges() for H in cleaned_nx], np.int64),
        emb_trained=np.asarray(Z, np.float32),
    )


# --------------------------------------------------------------------------
# curves and projection, shared by the UI bundle and the PNGs


def curve_bundle(greedy, baselines: dict, classes: list[str]) -> dict:
    class_curve = np.asarray(greedy.class_curve)
    # `mean` is the objective's curve (the key the plots and older bundles
    # read); `silhouette` and `balanced` are both measures, whatever was optimised.
    out = {
        "t_stop": greedy.t_stop,
        "objective": greedy.objective,
        "greedy": {"mean": [_r(v) for v in greedy.curve],
                   "silhouette": [_r(v) for v in greedy.curve_mean],
                   "balanced": [_r(v) for v in greedy.curve_balanced],
                   "dbcv": [_r(v) for v in greedy.curve_dbcv],
                   "classes": {c: [_r(v) for v in class_curve[:, i]] for i, c in enumerate(classes)}},
        "hoods": greedy.hood_curve,
    }
    for kind, b in baselines.items():
        out[kind] = {
            "mean": [_r(v) for v in b.curves.mean(0)],
            "std": [_r(v) for v in b.curves.std(0)],
            "silhouette": {"mean": [_r(v) for v in b.curves_mean.mean(0)],
                           "std": [_r(v) for v in b.curves_mean.std(0)]},
            "balanced": {"mean": [_r(v) for v in b.curves_balanced.mean(0)],
                         "std": [_r(v) for v in b.curves_balanced.std(0)]},
            "dbcv": {"mean": [_r(v) for v in b.curves_dbcv.mean(0)],
                     "std": [_r(v) for v in b.curves_dbcv.std(0)]},
            "classes": {c: {"mean": [_r(v) for v in b.class_curves[:, :, i].mean(0)],
                            "std": [_r(v) for v in b.class_curves[:, :, i].std(0)]}
                        for i, c in enumerate(classes)},
        }
    return out


def pca_bundle(greedy, graphs, classes, y) -> dict:
    """PCA fitted once on the original KB; the cleaned KB projected on the same axes."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=0).fit(greedy.Z0)
    before, after = pca.transform(greedy.Z0), pca.transform(greedy.Z_stop)
    return {
        "explained": [_r(v) for v in pca.explained_variance_ratio_],
        "points": [{"label": kg.label, "scenario": kg.scenario, "graph_id": kg.graph_id,
                    "before": [_r(v) for v in before[g]], "after": [_r(v) for v in after[g]],
                    "removed": len(greedy.deleted_stop[g])}
                   for g, kg in enumerate(graphs)],
    }


# --------------------------------------------------------------------------
# figures


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_all(out: Path, curves: dict, classes: list[str], graph_rows: list[dict], pca: dict,
             t_stop: int) -> None:
    from .plots import _plt, _save

    plt = _plt()

    # 1. Mean silhouette against deletions taken.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _curve_panel(ax, curves, None, t_stop)
    ax.set_xlabel("deletions taken", color=INK_2)
    ax.set_ylabel({"balanced": "class-balanced silhouette", "dbcv": "DBCV"}.get(
        curves.get("objective"), "mean silhouette (training attacks)"), color=INK_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, out / "silhouette_curve.png")

    # 2. Per class: small multiples, one class per panel.
    cols = 4
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.5 * rows), squeeze=False)
    for ax, name in zip(axes.flat, classes):
        _curve_panel(ax, curves, name, t_stop)
        ax.set_title(name, fontsize=9, color=INK)
    spare = list(axes.flat)[len(classes):]
    for ax in spare:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if spare:  # the legend goes in the first empty panel
        spare[0].legend(handles, labels, loc="center", frameon=False, fontsize=8)
    else:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.supxlabel("deletions taken", fontsize=9, color=INK_2)
    fig.supylabel("class mean silhouette", fontsize=9, color=INK_2)
    _save(fig, out / "per_class_curves.png")

    # 3. Share of each graph removed, over the graphs that could lose anything.
    fracs = np.asarray([r["nodes_removed_pct"] for r in graph_rows if r["budget"] > 0])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.linspace(0, 0.5, 11)
    ax.hist(fracs, bins=bins, color=SERIES["greedy"], edgecolor="white", linewidth=2)
    _style(ax)
    ax.set_xlabel("share of the graph's alerts deleted (nodes)", color=INK_2)
    ax.set_ylabel("graphs", color=INK_2)
    ax.set_title(f"{int((fracs > 0).sum())} of {len(fracs)} reducible graphs touched",
                 fontsize=9, color=INK)
    _save(fig, out / "frac_removed_hist.png")

    # 4. PCA before / after, same basis.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharex=True, sharey=True)
    points = pca["points"]
    for ax, key, title in ((axes[0], "before", "original KB"), (axes[1], "after", "cleaned KB")):
        for i, name in enumerate(classes):
            xy = np.asarray([p[key] for p in points if p["label"] == name], np.float64)
            if not len(xy):
                continue
            ax.scatter(xy[:, 0], xy[:, 1], s=22, color=SLOTS[i % len(SLOTS)],
                       marker=MARKERS[(i // len(SLOTS)) % len(MARKERS)],
                       edgecolors="white", linewidths=0.6, label=f"{name} ({len(xy)})")
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel(f"PC1 ({pca['explained'][0]:.1%})", color=INK_2)
    axes[0].set_ylabel(f"PC2 ({pca['explained'][1]:.1%})", color=INK_2)
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("PCA fitted on the original KB; cleaned KB projected on the same axes",
                 fontsize=9, color=INK_2)
    _save(fig, out / "pca_before_after.png")


def _curve_panel(ax, curves: dict, name: str | None, t_stop: int) -> None:
    def pick(kind):
        entry = curves.get(kind)
        if entry is None:
            return None
        return entry if name is None else entry["classes"][name]

    for kind in ("matched", "global"):
        entry = pick(kind)
        if entry is None:
            continue
        mean = np.asarray([np.nan if v is None else v for v in entry["mean"]])
        std = np.asarray([np.nan if v is None else v for v in entry["std"]])
        x = np.arange(len(mean))
        ax.fill_between(x, mean - std, mean + std, color=SERIES[kind], alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=SERIES[kind], linewidth=1.4, label=f"{SERIES_LABEL[kind]}, mean ± std")
    greedy = pick("greedy")
    values = greedy if name is not None else greedy["mean"]
    ax.plot(np.arange(len(values)), [np.nan if v is None else v for v in values],
            color=SERIES["greedy"], linewidth=2, label=SERIES_LABEL["greedy"])
    ax.axvline(t_stop, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    _style(ax)
