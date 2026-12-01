"""End-to-end run: load, split, train, evaluate, plot, write artifacts."""

from __future__ import annotations

import json
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..naming import TIMESTAMP_FORMAT, _slug
from ..progress import Progress, null_progress
from . import plots as gen_plots
from . import report as gen_report
from .config import BENIGN, GenConfig
from .data import (
    FeatureStats,
    Splits,
    load_dataset,
    resolve_graph_file,
    scenario_name,
    split_by_scenario,
    split_graphs,
    standardise,
)
from .evaluate import (
    SpaceReport,
    core_attack_neighbors,
    detection_scores,
    evaluate_space,
    pair_scores_from_embeddings,
)
from .model import build_model, default_device, embed_all, mean_pool_baseline, model_device
from .pairs import PairBatch, fixed_pairs
from .train import train


def run_name(
    source: Path | Sequence[Path],
    config: GenConfig,
    *,
    holdout: Sequence[str] = (),
    now: datetime | None = None,
) -> str:
    """`gen-<timestamp>__<scenario>__<settings>`, sortable and self-describing.

    A pooled run names the fold rather than a scenario -- `x6-holdout-a+b` --
    because what identifies it is which files were kept back, not which were
    trained on.
    """
    stamp = (now or datetime.now()).strftime(TIMESTAMP_FORMAT)
    sources = [source] if isinstance(source, Path) else list(source)
    if len(sources) > 1:
        trained = len(sources) - len(holdout)
        label = f"x{trained}-holdout-{'-'.join(_slug(h) for h in holdout)}" if holdout \
            else f"x{len(sources)}-pooled"
    else:
        one = sources[0]
        label = one.parent.name.split("__")[1] if "__" in one.parent.name else one.stem
    parts = [
        f"n{config.training.n_steps}",
        f"b{config.data.max_benign}",
        f"d{config.model.graph_rep_dim}",
        f"L{config.model.n_prop_layers}",
    ]
    if config.seed:
        parts.append(f"s{config.seed}")
    return f"gen-{stamp}__{_slug(label)}__{'_'.join(parts)}"


def run_dir_name(name: str) -> str:
    """A run name safe to use as both a directory and a URL path segment."""
    return _slug(name.replace("+", "-"))


@dataclass(slots=True)
class RunResult:
    run_dir: Path
    report: dict
    written: list[Path]


def _json_safe(value):
    """Replace non-finite floats with null so the output is valid JSON.

    `json.dumps` emits bare `NaN` and `Infinity` by default, which Python reads
    back happily and every other JSON parser rejects. Several metrics are
    legitimately undefined -- a silhouette over one class, an AUC where only one
    label is present -- so they have to survive as null rather than as a token
    that makes the whole file unparseable.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.floating):
        return _json_safe(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _class_split_counts(labels: np.ndarray, splits: Splits) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for label in sorted(set(labels.tolist()), key=lambda c: (c != BENIGN, c)):
        rows = labels == label
        out[label] = {
            "total": int(rows.sum()),
            **{name: int(rows[idx].sum()) for name, idx in splits.as_dict().items()},
        }
    return out


def _scenario_block(dataset, splits: Splits, holdout, files,
                    pair_origins: dict, sampler: dict) -> dict:
    """Who trained, who was kept back, and what each file contributed.

    Empty for a single-source run: there is nothing to say about which file a
    graph came from when they all came from the same one.
    """
    names = dataset.scenario_names
    if not names:
        return {}

    counts = dataset.scenario_label_counts()
    split_of = np.empty(len(dataset), dtype=object)
    for split, idx in splits.as_dict().items():
        split_of[idx] = split

    per_scenario = {}
    for scenario in names:
        rows = dataset.scenarios == scenario
        labels = dataset.labels[rows]
        per_scenario[scenario] = {
            "role": "test" if scenario in holdout else "train",
            "n_graphs": int(rows.sum()),
            "n_attacks": int((labels != BENIGN).sum()),
            "n_benign": int((labels == BENIGN).sum()),
            "attack_classes": sorted({c for c in labels.tolist() if c != BENIGN}),
            "label_counts": counts.get(scenario, {}),
            "split_sizes": {
                split: int((split_of[rows] == split).sum())
                for split in ("train", "val", "test")
            },
        }

    origins = pair_origins or {}
    drawn = sum(origins.values()) or 1
    return {
        "train": [s for s in names if s not in holdout],
        "holdout": list(holdout),
        "sources": {scenario_name(f): str(f) for f in files},
        "per_scenario": per_scenario,
        # What the sampler actually drew over the whole run. Stated as an
        # observed count, not as the configured probability: the two differ
        # whenever a class lives in only one file and the cross-file draw had to
        # fall back.
        "training_pairs": {
            "counts": origins,
            "share_cross_file": origins.get("cross_file", 0) / drawn,
            "p_cross_scenario_requested": (sampler or {}).get("p_cross_scenario"),
            "classes_in_multiple_files": (sampler or {}).get("classes_in_multiple_files", []),
        },
    }


# Metrics the verdict is decided on, best first. The gallery ones are the
# operational question -- does an incoming graph land on its counterparts in
# the labelled training corpus -- and the binary detector is kept beside them
# because it is the only one of the four with enough positives to be steady.
# The core classes, in the order the verdict names them.
CORE_ATTACK_ORDER = ("privilege_escalation", "network_scans", "service_scans", "webshell",
                     "reverse_shell", "service_stop", "wpscan")
VERDICT_METRICS = (
    ("gallery_detection_ap_core", "core-attack detection AP"),
    ("gallery_macro_map", "training-corpus retrieval mAP"),
    ("gallery_attack_f1", "training-corpus 1-NN attack macro-F1"),
    ("gallery_detection_ap", "macro per-class detection AP"),
    ("detection_ap", "binary detection AP"),
)
# What a run without a gallery block falls back to: the pre-gallery pair of
# metrics, so an old run still gets a verdict rather than an empty one.
VERDICT_METRICS_LEGACY = (
    ("macro_map", "retrieval mAP"),
    ("detection_ap", "detection AP"),
)


def _verdict(spaces: dict[str, SpaceReport], excluded: Sequence[str] = ()) -> dict:
    """State plainly whether training beat doing nothing.

    Written to be readable when the answer is no, because on graphs this small
    that is a real possibility and it is the finding that matters.

    `status` and `metrics` exist so a reader does not have to parse the prose.
    The three headline sentences are unchanged on purpose: `report.md` and
    anything already matching on them keep working.
    """
    trained = spaces["trained"].headline()
    rivals = {name: s.headline() for name, s in spaces.items() if name != "trained"}
    keys = (VERDICT_METRICS if spaces["trained"].gallery.get("available")
            else VERDICT_METRICS_LEGACY)

    # Named from what the run kept: a class dropped with --exclude-class is not
    # scored, so it is not listed either.
    core_names = ", ".join(c for c in CORE_ATTACK_ORDER if c not in excluded)
    detail, metrics, wins = [], [], []
    for metric, pretty in keys:
        if metric == "gallery_detection_ap_core":
            pretty = f"{pretty} ({core_names})"
        best_name, best = max(
            rivals.items(),
            key=lambda kv: (kv[1][metric] if kv[1][metric] == kv[1][metric] else -np.inf),
        )
        value, rival = trained[metric], best[metric]
        beaten = value == value and rival == rival and value > rival
        wins.append(beaten)
        detail.append(
            f"{pretty}: trained {value:.4f} vs best baseline ({best_name}) {rival:.4f}"
            f" — {'better' if beaten else 'NOT better'}."
        )
        metrics.append({"key": metric, "label": pretty, "trained": value,
                        "rival": rival, "rival_space": best_name, "better": beaten})

    # The core-attack detection AP is the main evaluation: it is the metric
    # restricted to the attack classes an operator actually cares about
    # catching (privilege escalation, scans, webshells, reverse shells,
    # service stops, wpscan), rather than the high-volume scanning/cracking
    # noise that otherwise dominates the macro averages below. When it is
    # available, the headline and status are decided on it alone; the other
    # metrics are still fully computed and listed in `detail`/`metrics` for
    # context, exactly as before.
    core = next((m for m in metrics if m["key"] == "gallery_detection_ap_core"), None)
    if core is not None and core["trained"] == core["trained"]:  # not NaN
        headline = (
            f"Core-attack detection AP (the main evaluation): trained {core['trained']:.4f} "
            f"vs best baseline ({core['rival_space']}) {core['rival']:.4f} — "
            f"{'better' if core['better'] else 'NOT better'}. It also beats the "
            f"baselines on {sum(wins)} of {len(wins)} metrics overall."
        )
        status = "better" if core["better"] else "worse"
    elif all(wins):
        headline = ("The trained embedding beats both baselines on every metric "
                    f"below ({len(wins)} of {len(wins)}).")
        status = "better"
    elif any(wins):
        headline = ("The trained embedding beats the baselines on "
                    f"{sum(wins)} of {len(wins)} metrics but not the rest.")
        status = "mixed"
    else:
        headline = ("The trained embedding does NOT beat the baselines. On graphs this "
                    "small the node features alone carry most of the signal.")
        status = "worse"
    return {"headline": headline, "detail": detail, "status": status,
            "metrics": metrics}


def run(
    source: str | Path | Sequence[str | Path],
    config: GenConfig,
    *,
    out_root: str | Path = "reports",
    preset: str = "minimal",
    holdout_scenarios: Sequence[str] = (),
    name: str | None = None,
    make_plots: bool = True,
    export_gallery: bool = True,
    eval_checkpoints: bool = True,
    progress: Progress | None = None,
    command: str | None = None,
) -> RunResult:
    """Load, split, train, then hand over to `evaluate_run`.

    The split at `evaluate_run` is what lets `reevaluate` re-score a finished
    run without retraining it: everything after the optimiser stops is the same
    code either way, so the two paths cannot drift.
    """
    progress = progress or null_progress()
    config.validate()

    sources = [source] if isinstance(source, (str, Path)) else list(source)
    files = [resolve_graph_file(p, preset) for p in sources]
    # A run directory is addressed by name in a URL by a viewer, and a `+`
    # there does not survive routing. Normalise once, here, so the directory
    # name and the `run_name` in the report can never disagree.
    holdout = tuple(dict.fromkeys(holdout_scenarios))
    # Fixed before training rather than when the report is written, because the
    # `save_every` checkpoints go inside the run directory as training goes.
    name = run_dir_name(name) if name else run_name(files, config, holdout=holdout)
    run_dir = Path(out_root) / name
    dataset = load_dataset(sources, config.data, preset=preset,
                           rng=np.random.default_rng(config.seed), progress=progress)

    splits = _split(dataset, holdout, config, n_files=len(files))

    stats = FeatureStats.fit(dataset.graphs, splits.train) if config.data.standardise else None
    raw_graphs = dataset.graphs
    if stats is not None:
        dataset = standardise(dataset, stats)

    result = train(dataset, splits, config, checkpoint_dir=run_dir / CHECKPOINT_DIR,
                   progress=progress)

    training_block = {
        "n_steps": config.training.n_steps,
        "best_val_auc": result.best_val_auc,
        "best_step": result.best_step,
        "elapsed_s": result.elapsed_s,
        "n_threads": config.training.n_threads,
        "n_parameters": sum(p.numel() for p in result.model.parameters()),
        "history": result.history.to_dict(),
        "pair_origins": result.pair_origins,
        "sampler": result.sampler,
        "checkpoints": result.checkpoints,
    }
    common = dict(raw_graphs=raw_graphs, stats=stats, files=files, sources=sources,
                  holdout=holdout, out_root=out_root, make_plots=make_plots,
                  export_gallery=export_gallery, progress=progress, command=command)
    main = evaluate_run(dataset, splits, result.model, config, name=name,
                        run_dir=run_dir, training_block=training_block, **common)
    if eval_checkpoints and result.checkpoints:
        _score_checkpoints(dataset, splits, config, result.checkpoints,
                           parent_dir=run_dir, parent_name=name,
                           training_block=training_block, **common)
    return main


CHECKPOINT_DIR = "checkpoints"


def checkpoint_run_name(parent: str, step: int) -> str:
    """`<parent>-step0005000`: sorts by step and lists next to its parent."""
    return f"{parent}-step{step:07d}"


def _score_checkpoints(dataset, splits, config: GenConfig, checkpoints: Sequence[dict],
                       *, parent_dir: Path, parent_name: str, training_block: dict,
                       progress: Progress | None = None, **common) -> list[RunResult]:
    """Score each saved checkpoint as a run of its own, beside its parent.

    A sibling directory rather than a subdirectory, so a viewer lists it like
    any other run with no changes. The training block is the parent's, plus
    which step these weights are from.
    """
    import torch

    progress = progress or null_progress()
    results = []
    for checkpoint in checkpoints:
        step = int(checkpoint["step"])
        state = torch.load(parent_dir / CHECKPOINT_DIR / checkpoint["file"],
                           map_location="cpu", weights_only=False)
        model = build_model(config.model, dataset.node_dim, dataset.edge_dim)
        model.load_state_dict(state["state_dict"])
        model.to(default_device())
        name = checkpoint_run_name(parent_name, step)
        progress.note(f"scoring checkpoint at step {step:,} -> {name}")
        results.append(evaluate_run(
            dataset, splits, model, config, name=name, progress=progress,
            training_block={**training_block, "checkpoint_of": parent_name,
                            "checkpoint_step": step,
                            "checkpoint_val_auc": checkpoint.get("val_auc")},
            **common,
        ))
    return results


def _split(dataset, holdout: Sequence[str], config: GenConfig, *, n_files: int) -> Splits:
    """The one place the split is decided, so `run` and `reevaluate` agree."""
    if holdout:
        if n_files < 2:
            raise ValueError(
                "holding out a scenario needs more than one build run; pass every "
                "run directory you want pooled"
            )
        return split_by_scenario(dataset.scenarios, dataset.labels, holdout,
                                 config.data, config.seed)
    return split_graphs(dataset.labels, config.data, config.seed)


def evaluate_run(
    dataset,
    splits: Splits,
    model,
    config: GenConfig,
    *,
    raw_graphs,
    stats,
    files,
    sources,
    holdout: Sequence[str] = (),
    name: str | None = None,
    out_root: str | Path = "reports",
    make_plots: bool = True,
    export_gallery: bool = True,
    progress: Progress | None = None,
    command: str | None = None,
    training_block: dict | None = None,
    run_dir: Path | None = None,
    extra: dict | None = None,
) -> RunResult:
    """Everything after the optimiser stops: embed, score, plot, write."""
    progress = progress or null_progress()
    holdout = tuple(holdout)

    # -- embeddings, once, reused by every metric --------------------------
    test_pairs = fixed_pairs(splits.test, dataset.labels, config.pairs,
                             config.training.n_test_pairs, seed=config.seed + 5,
                             scenarios=dataset.scenarios)
    test_labels = dataset.labels[splits.test]
    train_labels = dataset.labels[splits.train]
    test_scenarios = dataset.scenarios[splits.test]
    train_scenarios = dataset.scenarios[splits.train]
    test_graph_ids = np.asarray([dataset.graphs[i].graph_id for i in splits.test])
    train_graph_ids = np.asarray([dataset.graphs[i].graph_id for i in splits.train])
    row_of = {int(g): i for i, g in enumerate(splits.test)}
    # A gallery drawn from files the queries also came from measures
    # near-duplicate retrieval rather than inference; the report says which.
    split_kind = "by_scenario" if splits.by_scenario else "by_graph"

    spaces: dict[str, SpaceReport] = {}
    embeddings: dict[str, np.ndarray] = {}
    train_embeddings: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    detection: dict[str, np.ndarray] = {}
    gallery_columns: dict[str, np.ndarray] = {}

    def add(name_: str, test_emb: np.ndarray, train_emb: np.ndarray) -> None:
        embeddings[name_] = test_emb
        train_embeddings[name_] = train_emb
        scores[name_] = pair_scores_from_embeddings(test_emb, test_pairs, row_of)
        spaces[name_] = evaluate_space(
            name_, test_emb, test_labels, train_emb, train_labels,
            pair_scores=scores[name_], test_pairs=test_pairs,
            unseen=splits.unseen_classes, macro_exclude=splits.macro_exclude,
            test_scenarios=test_scenarios, margin=config.training.margin,
            split_kind=split_kind,
        )
        # The same score the detection metrics are computed from, kept per graph
        # so a reader can see the ranking rather than only its summary.
        best_k = int(spaces[name_].detection.get("best_k", "knn1").removeprefix("knn") or 1)
        reference = train_emb[train_labels != BENIGN]
        if len(reference):
            detection[name_] = detection_scores(test_emb, reference, best_k)
        spaces[name_].core_neighbors = core_attack_neighbors(
            test_labels, test_scenarios, test_graph_ids,
            test_embeddings=test_emb, train_embeddings=train_emb,
            train_labels=train_labels, train_scenarios=train_scenarios,
            train_graph_ids=train_graph_ids,
        )
        _gallery_columns(gallery_columns, name_, spaces[name_])

    add("trained",
        embed_all(model, dataset.graphs, splits.test, progress=progress,
                  label="embedding test"),
        embed_all(model, dataset.graphs, splits.train, progress=progress,
                  label="embedding train"))

    # Same architecture, never trained: isolates what the objective contributed
    # from what the architecture alone gives you.
    #
    # Seeded explicitly, because otherwise its weights depend on how much
    # randomness training happened to consume first -- which makes the baseline
    # a different baseline every time the step count changes, and makes
    # re-evaluating a finished run produce numbers the run itself never had.
    # +7 is unclaimed: the seed itself and +1/+2 go to `seed_everything`, +3 to
    # the train sampler, +4 to the validation pairs and +5 to the test pairs.
    import torch

    torch.manual_seed(config.seed + 7)
    untrained = build_model(config.model, dataset.node_dim, dataset.edge_dim).to(
        model_device(model))
    add("untrained",
        embed_all(untrained, dataset.graphs, splits.test),
        embed_all(untrained, dataset.graphs, splits.train))

    # No message passing at all, on the *unstandardised* features, which is what
    # someone would actually reach for as a cheap alternative.
    add("meanpool",
        mean_pool_baseline(raw_graphs, splits.test),
        mean_pool_baseline(raw_graphs, splits.train))

    training_block = dict(training_block or {})
    sizes = np.asarray([g.n_nodes for g in dataset.graphs])
    report = {
        "run_name": name or run_name(files, config, holdout=holdout),
        "command": command or "alertgraph train-gen " + " ".join(
            shlex.quote(str(s)) for s in sources),
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "dataset": {
            "source": str(files[0]),
            "sources": [str(f) for f in files],
            "preset": dataset.preset,
            "fingerprint": dataset.fingerprint,
            "node_dim": dataset.node_dim,
            "edge_dim": dataset.edge_dim,
            "n_graphs": len(dataset),
            "max_benign": config.data.max_benign,
            "excluded_classes": list(config.data.exclude_classes),
            "median_nodes": int(np.median(sizes)),
            "split_sizes": [len(splits.train), len(splits.val), len(splits.test)],
            "unseen_classes": list(splits.unseen_classes),
            "macro_excluded_classes": list(splits.macro_exclude),
            "class_split_counts": _class_split_counts(dataset.labels, splits),
            "gallery": _gallery_block(train_labels, split_kind),
        },
        "scenarios": _scenario_block(
            dataset, splits, holdout, files,
            training_block.get("pair_origins", {}), training_block.get("sampler", {})),
        "training": training_block,
        "spaces": {k: v.to_dict() for k, v in spaces.items()},
        "verdict": _verdict(spaces, config.data.exclude_classes),
        **(extra or {}),
    }

    run_dir = Path(run_dir) if run_dir is not None else Path(out_root) / report["run_name"]
    # Rebase the pair indices onto the exported test table so the saved arrays
    # are self-contained.
    exported_pairs = PairBatch(
        left=np.asarray([row_of[int(i)] for i in test_pairs.left], np.int64),
        right=np.asarray([row_of[int(i)] for i in test_pairs.right], np.int64),
        labels=test_pairs.labels, kinds=test_pairs.kinds,
        origins=test_pairs.origins,
    )
    written = _write(run_dir, report, model, spaces, embeddings, scores, detection,
                     gallery_columns, test_pairs, exported_pairs,
                     [dataset.graphs[i] for i in splits.test],
                     test_labels, test_scenarios,
                     [dataset.graphs[i] for i in splits.train],
                     train_labels, train_scenarios, train_embeddings,
                     stats, config, make_plots=make_plots,
                     export_gallery=export_gallery, progress=progress)
    return RunResult(run_dir=run_dir, report=report, written=written)


def _gallery_block(train_labels: np.ndarray, split_kind: str) -> dict:
    """What the labelled corpus an incoming graph is matched against contains."""
    labels, counts = np.unique(train_labels, return_counts=True)
    return {
        "split": "train",
        "split_kind": split_kind,
        "n": int(len(train_labels)),
        "n_attacks": int((train_labels != BENIGN).sum()),
        "class_counts": {str(c): int(n) for c, n in zip(labels.tolist(), counts.tolist())},
    }


def _gallery_columns(out: dict, name: str, space: SpaceReport) -> None:
    """Per-test-graph gallery lookup results, for export.

    The dashboard reads these rather than recomputing distances in the browser.
    It is not an optimisation: the stored embeddings are float32 and the
    browser would widen them to float64, so a recomputed ranking disagrees with
    the reported one at near-ties, and the point the user clicked would name a
    different neighbour than the report does.
    """
    scan = space.scan
    if scan is None:
        return
    best_k = int(space.gallery.get("knn", {}).get("best_k", "knn1").removeprefix("knn") or 1)
    predicted = scan.predicted.get(best_k)
    if predicted is None:
        predicted = scan.predicted[min(scan.predicted)]
    out.setdefault("gallery_class_names", np.asarray(scan.gallery_classes))
    out[f"gallery_predicted_{name}"] = predicted
    out[f"gallery_pred_distance_{name}"] = scan.topk_distance[:, 0].astype(np.float32)
    out[f"gallery_nn_index_{name}"] = scan.topk_index.astype(np.int32)
    out[f"gallery_nn_distance_{name}"] = scan.topk_distance.astype(np.float32)
    out[f"gallery_class_distance_{name}"] = scan.nearest_per_class.astype(np.float32)


def reevaluate(
    gen_run: str | Path,
    source: str | Path | Sequence[str | Path],
    *,
    preset: str | None = None,
    make_plots: bool = True,
    export_gallery: bool = True,
    progress: Progress | None = None,
) -> RunResult:
    """Re-score a finished run from its saved model, without retraining it.

    Training is the expensive half and nothing about it changes when a metric
    does, so this reloads `model.pt`, re-derives the identical split from the
    recorded seed, and runs the evaluation half again in place.

    The split is re-derived rather than stored, so it is checked rather than
    trusted: a different `alertgraph` version, a rebuilt source or an edited
    config would all produce a plausible-looking report over a different set of
    graphs. Any disagreement is an error, not a warning.
    """
    import torch

    progress = progress or null_progress()
    run_dir = Path(gen_run)
    loaded = _reload(run_dir, source, preset, progress)
    previous, config, dataset, splits = (loaded["previous"], loaded["config"],
                                         loaded["dataset"], loaded["splits"])

    state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    if dataset.fingerprint != state.get("fingerprint"):
        raise ValueError(
            f"node schema fingerprint {dataset.fingerprint} does not match the "
            f"model's {state.get('fingerprint')}; these are different feature "
            "spaces and the embeddings would be meaningless"
        )

    model = build_model(config.model, dataset.node_dim, dataset.edge_dim)
    model.load_state_dict(state["state_dict"])
    model.to(default_device())

    return evaluate_run(
        dataset, splits, model, config,
        raw_graphs=loaded["raw_graphs"], stats=loaded["stats"], files=loaded["files"],
        sources=loaded["sources"], holdout=loaded["holdout"],
        name=previous["run_name"], run_dir=run_dir,
        make_plots=make_plots, export_gallery=export_gallery, progress=progress,
        command=previous.get("command"),
        training_block=previous.get("training", {}),
        extra={"created": previous.get("created"),
               "reevaluated": datetime.now().isoformat(timespec="seconds")},
    )


def score_checkpoints(
    gen_run: str | Path,
    source: str | Path | Sequence[str | Path],
    *,
    steps: Sequence[int] | None = None,
    preset: str | None = None,
    make_plots: bool = True,
    export_gallery: bool = True,
    progress: Progress | None = None,
) -> list[RunResult]:
    """Score a finished run's `save_every` checkpoints, each as its own run.

    For a run trained with `--no-eval-checkpoints`, or to rescore after a
    metric change. `steps` picks which; None means every one saved.
    """
    progress = progress or null_progress()
    run_dir = Path(gen_run)
    previous = json.loads((run_dir / "report.json").read_text())
    saved = (previous.get("training") or {}).get("checkpoints") or []
    if steps is not None:
        wanted = set(steps)
        missing = wanted - {int(c["step"]) for c in saved}
        if missing:
            raise ValueError(
                f"no checkpoint saved at step(s) {sorted(missing)}; this run has "
                f"{[int(c['step']) for c in saved] or 'none'}")
        saved = [c for c in saved if int(c["step"]) in wanted]
    if not saved:
        raise ValueError(f"{run_dir} has no saved checkpoints (train with --save-every)")

    loaded = _reload(run_dir, source, preset, progress)
    return _score_checkpoints(
        loaded["dataset"], loaded["splits"], loaded["config"], saved,
        parent_dir=run_dir, parent_name=previous["run_name"],
        training_block=previous.get("training", {}),
        raw_graphs=loaded["raw_graphs"], stats=loaded["stats"], files=loaded["files"],
        sources=loaded["sources"], holdout=loaded["holdout"],
        out_root=run_dir.parent, make_plots=make_plots,
        export_gallery=export_gallery, progress=progress,
        command=previous.get("command"),
    )


def _reload(run_dir: Path, source, preset: str | None, progress) -> dict:
    """Rebuild a finished run's dataset and split, checked against its report."""
    previous = json.loads((run_dir / "report.json").read_text())
    config = GenConfig.from_dict(previous["config"])
    config.validate()
    preset = preset or previous["dataset"].get("preset") or "minimal"

    sources = [source] if isinstance(source, (str, Path)) else list(source)
    files = [resolve_graph_file(p, preset) for p in sources]
    dataset = load_dataset(sources, config.data, preset=preset,
                           rng=np.random.default_rng(config.seed), progress=progress)

    holdout = tuple((previous.get("scenarios") or {}).get("holdout", ()))
    splits = _split(dataset, holdout, config, n_files=len(files))
    _check_split_unchanged(previous, dataset, splits)

    raw_graphs = dataset.graphs
    stats_path = run_dir / "feature_stats.npz"
    stats = FeatureStats.load(stats_path) if stats_path.exists() else None
    if stats is not None:
        dataset = standardise(dataset, stats)
    return {"previous": previous, "config": config, "sources": sources,
            "files": files, "dataset": dataset, "holdout": holdout,
            "splits": splits, "raw_graphs": raw_graphs, "stats": stats}


def _check_split_unchanged(previous: dict, dataset, splits: Splits) -> None:
    """Refuse to overwrite a report whose split no longer reproduces."""
    stored = previous.get("dataset", {})
    now = {
        "split_sizes": [len(splits.train), len(splits.val), len(splits.test)],
        "class_split_counts": _class_split_counts(dataset.labels, splits),
        "n_graphs": len(dataset),
    }
    for key, value in now.items():
        if key in stored and stored[key] != value:
            raise ValueError(
                f"re-deriving the split gave a different {key}:\n"
                f"  stored: {stored[key]}\n  now:    {value}\n"
                "The sources, the config or the splitting code have changed, so "
                "re-evaluating in place would write numbers for a different set "
                "of graphs under the old run's name. Retrain instead."
            )


def _write(run_dir, report, model, spaces, embeddings, scores, detection,
           gallery_columns, test_pairs, exported_pairs, test_graphs, test_labels,
           test_scenarios, train_graphs, train_labels, train_scenarios,
           train_embeddings, stats, config, *, make_plots: bool,
           export_gallery: bool, progress) -> list[Path]:
    import torch

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(path: Path) -> Path:
        written.append(path)
        return path

    (run_dir / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, sort_keys=True, default=str))
    save(run_dir / "report.json")

    torch.save({"state_dict": model.state_dict(),
                "config": config.to_dict(),
                "node_dim": report["dataset"]["node_dim"],
                "edge_dim": report["dataset"]["edge_dim"],
                "fingerprint": report["dataset"]["fingerprint"]},
               run_dir / "model.pt")
    save(run_dir / "model.pt")

    if stats is not None:
        save(stats.save(run_dir / "feature_stats.npz"))

    # Everything a reader (or a viewer) needs to redraw and re-interrogate the
    # run without rerunning it: the vectors, what each point is, the held-out
    # pair set with each space's score for it, the detector's ranking, and the
    # training-corpus lookup each held-out graph got.
    np.savez_compressed(
        run_dir / "embeddings.npz",
        labels=test_labels,
        scenarios=test_scenarios,
        graph_ids=np.asarray([g.graph_id for g in test_graphs], np.int64),
        n_nodes=np.asarray([g.n_nodes for g in test_graphs], np.int64),
        n_edges=np.asarray([g.n_edges for g in test_graphs], np.int64),
        pair_left=exported_pairs.left, pair_right=exported_pairs.right,
        pair_labels=exported_pairs.labels, pair_kinds=exported_pairs.kinds,
        pair_origins=exported_pairs.origins,
        **{f"emb_{k}": v for k, v in embeddings.items()},
        **{f"pair_score_{k}": v for k, v in scores.items()},
        **{f"detect_score_{k}": v for k, v in detection.items()},
        **gallery_columns,
    )
    save(run_dir / "embeddings.npz")

    # The corpus the lookup ran against, in its own file: the dashboard only
    # needs it to draw the training graphs behind the held-out ones, and that
    # is a second click rather than the first paint.
    if export_gallery and train_embeddings:
        np.savez_compressed(
            run_dir / "gallery.npz",
            labels=train_labels,
            scenarios=train_scenarios,
            graph_ids=np.asarray([g.graph_id for g in train_graphs], np.int64),
            n_nodes=np.asarray([g.n_nodes for g in train_graphs], np.int64),
            n_edges=np.asarray([g.n_edges for g in train_graphs], np.int64),
            **{f"emb_{k}": v.astype(np.float32) for k, v in train_embeddings.items()},
        )
        save(run_dir / "gallery.npz")

    made: dict[str, Path] = {}
    if make_plots:
        cross = bool(report.get("scenarios"))
        trained = spaces["trained"]
        has_gallery = bool(trained.gallery.get("available"))
        n_plots = (len(gen_plots.PLOT_SPECS)
                   + (len(gen_plots.SCENARIO_PLOT_SPECS) if cross else 0)
                   + (len(gen_plots.GALLERY_PLOT_SPECS) if has_gallery else 0))
        task = progress.task("rendering plots", n_plots)
        made["pca_embeddings"] = gen_plots.plot_pca(
            embeddings["trained"], test_labels, run_dir / "plots" / "pca_embeddings.png",
            title=f"Alert graph embeddings — {report['run_name']}")
        task.update()
        made["pair_distance_hist"] = gen_plots.plot_pair_distances(
            scores["trained"], test_pairs.labels, test_pairs.kinds,
            run_dir / "plots" / "pair_distance_hist.png", margin=config.training.margin)
        task.update()
        made["training_curves"] = gen_plots.plot_training_curves(
            report["training"].get("history", {}), run_dir / "plots" / "training_curves.png")
        task.update()
        made["class_distance_matrix"] = gen_plots.plot_distance_matrix(
            trained.geometry, run_dir / "plots" / "class_distance_matrix.png")
        task.update()
        made["confusion_1nn"] = gen_plots.plot_confusion(
            trained.knn, run_dir / "plots" / "confusion_1nn.png")
        task.update()
        if has_gallery:
            made["gallery_confusion"] = gen_plots.plot_gallery_confusion(
                trained.gallery["knn"], run_dir / "plots" / "gallery_confusion.png")
            task.update()
            made["gallery_detection_ap"] = gen_plots.plot_gallery_detection(
                {k: v.gallery for k, v in spaces.items()},
                run_dir / "plots" / "gallery_detection_ap.png")
            task.update()
        if cross:
            made["pair_distance_by_origin"] = gen_plots.plot_pair_distances_by_origin(
                scores["trained"], test_pairs.labels, test_pairs.origins,
                run_dir / "plots" / "pair_distance_by_origin.png")
            task.update()
            if trained.per_scenario:
                made["scenario_metrics"] = gen_plots.plot_scenario_metrics(
                    trained.per_scenario, run_dir / "plots" / "scenario_metrics.png",
                    baseline=spaces.get("meanpool").per_scenario if "meanpool" in spaces else None)
            task.update()
        task.close()
        written.extend(v for v in made.values() if v is not None)
        made = {k: v for k, v in made.items() if v is not None}

    (run_dir / "report.md").write_text(gen_report.render(report, plots=made))
    save(run_dir / "report.md")
    return written
