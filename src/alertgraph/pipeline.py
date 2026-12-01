"""End-to-end pipeline: load -> extract -> build -> vectorise -> report."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from .builder import BuildDiagnostics, build_alert_graphs
from .burst import merge_bursts
from .config import DEFAULT_PRESETS, AlertGraphConfig, FeatureConfig
from .features import NodeFeatureSchema, vectorise_graphs
from .io import save_graphs
from .parsing import Alert, load_alerts
from .progress import Progress, null_progress
from .properties import extract_all
from .report_md import render_index, render_markdown
from . import stats as stats_mod


@dataclass
class PresetResult:
    preset: str
    graphs: list[nx.DiGraph]
    diagnostics: BuildDiagnostics
    report: dict


@dataclass
class RunResult:
    alerts: list[Alert]
    dataset: dict
    schema: NodeFeatureSchema
    presets: dict[str, PresetResult] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def reports(self) -> dict[str, dict]:
        return {name: result.report for name, result in self.presets.items()}


def run(
    path: str | Path,
    *,
    presets: Sequence[str] = DEFAULT_PRESETS,
    config: AlertGraphConfig | None = None,
    feature_config: FeatureConfig | None = None,
    limit: int | None = None,
    vectorise: bool = True,
    progress: Progress | None = None,
    schema: NodeFeatureSchema | None = None,
) -> RunResult:
    """Build alert graphs once per preset over one dataset file.

    Property extraction and vocabulary fitting happen once and are shared by
    every preset, so the presets differ only in graph topology -- which is the
    comparison the report is for.
    """
    started = time.perf_counter()
    base = config or AlertGraphConfig()
    base.validate()
    progress = progress if progress is not None else null_progress()

    alerts, dataset = load_alerts(path, limit=limit, progress=progress)
    extract_all(alerts, base.properties, progress=progress)

    # A caller-supplied schema keeps every run in one feature space; fitting
    # per run would give each dataset its own incompatible vector layout.
    if schema is None:
        schema = NodeFeatureSchema(feature_config).fit(alerts)
    result = RunResult(alerts=alerts, dataset=dataset, schema=schema)

    for preset in presets:
        cfg = base.with_preset(preset)
        # Bursts depend on the preset's linking keys, so merge per preset.
        units = merge_bursts(alerts, cfg, gap=cfg.burst_gap) if cfg.burst_merge else alerts
        graphs, diag = build_alert_graphs(units, cfg, progress=progress)
        if vectorise:
            vectorise_graphs(graphs, units, schema, progress=progress,
                             label=f"vectorising [{preset}]")
        report = stats_mod.compute_stats(graphs, alerts, cfg, diag, preset)
        result.presets[preset] = PresetResult(preset, graphs, diag, report)

    result.elapsed_s = time.perf_counter() - started
    return result


def write_artifacts(result: RunResult, out_dir: Path, *, make_plots: bool = True,
                    draw_examples: int = 3, run_name: str | None = None,
                    progress: Progress | None = None,
                    save_graphs_to_disk: bool = False,
                    compress_graphs: bool = True) -> list[Path]:
    """Write every artifact for one run into `out_dir`.

    Plots are rendered before the Markdown report, so the report only links to
    figures that actually exist.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = progress if progress is not None else null_progress()
    written: list[Path] = []

    plot_paths: list[Path] = []
    if make_plots:
        try:
            from . import plots

            plot_paths = plots.render_all(
                result.reports,
                {p: r.graphs for p, r in result.presets.items()},
                {p: r.diagnostics for p, r in result.presets.items()},
                out_dir,
                draw_examples=draw_examples,
                progress=progress,
            )
            written.extend(plot_paths)
        except ImportError as exc:  # matplotlib absent -- degrade, do not fail
            print(f"[warn] plots skipped: {exc}")

    payload = {
        "run_name": run_name or out_dir.name,
        "dataset": result.dataset,
        "elapsed_s": result.elapsed_s,
        "node_feature_layout": result.schema.describe(),
        "node_feature_dim": result.schema.feature_dim,
        "node_schema_fingerprint": result.schema.fingerprint,
        "node_schema_fitted_on": result.schema.fitted_on,
        "presets": result.reports,
        "comparison": stats_mod.compare(result.reports) if len(result.presets) > 1 else {},
    }
    written.append(stats_mod.write_json(payload, out_dir / "report.json"))
    written.append(result.schema.save(out_dir / "node_schema.json"))

    for preset, preset_result in result.presets.items():
        rows = stats_mod.per_graph_rows(preset_result.graphs, preset)
        written.append(stats_mod.write_csv(rows, out_dir / f"graphs_{preset}.csv"))

    if save_graphs_to_disk:
        task = progress.task("saving graphs", len(result.presets))
        for preset, preset_result in result.presets.items():
            written.append(save_graphs(
                preset_result.graphs,
                out_dir / f"graphs_{preset}.pkl",
                preset=preset,
                config=preset_result.report["config"],
                node_feature_dim=result.schema.feature_dim,
                node_feature_layout=result.schema.describe(),
                node_schema_fingerprint=result.schema.fingerprint,
                compress=compress_graphs,
            ))
            task.update()
        task.close()

    summary = stats_mod.format_summary(result.reports, result.dataset)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    written.append(out_dir / "summary.txt")

    markdown = render_markdown(result, out_dir, plot_paths, run_name=run_name)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    written.append(out_dir / "report.md")

    return written


def write_index(root: Path) -> Path:
    """Refresh the chronological index of runs under `root`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "index.md"
    path.write_text(render_index(root), encoding="utf-8")
    return path
