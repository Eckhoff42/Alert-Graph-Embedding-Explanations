"""Command line interface: `alertgraph build <dataset>`."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from .config import (
    DEFAULT_PRESETS,
    IP_ORIGINS,
    PROPERTY_PRESETS,
    AlertGraphConfig,
    FeatureConfig,
    PropertyConfig,
)
from .naming import resolve_run_dir
from .features import NodeFeatureSchema
from .parsing import load_alerts
from .pipeline import run, write_artifacts, write_index
from .progress import Progress
from .stats import format_summary

DEFAULT_DATASET = "dataset/russellmitchell_test.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alertgraph", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build alert graphs and write a report")
    build.add_argument("dataset", nargs="?", default=DEFAULT_DATASET,
                       help=f"JSONL alert file (default: {DEFAULT_DATASET})")
    build.add_argument("--preset", action="append", choices=sorted(PROPERTY_PRESETS),
                       help="repeatable; default is minimal + full")
    build.add_argument("--time-cutoff", type=float, default=30.0)
    build.add_argument("--min-size", type=int, default=2)
    build.add_argument("--max-size", type=int, default=200)
    build.add_argument("--oversize-policy", choices=("drop", "split", "keep"), default="drop")
    build.add_argument("--ip-origins", default=",".join(IP_ORIGINS),
                       help="comma separated subset of agent,src_dest")
    build.add_argument("--merge-ip-origins", action="store_true",
                       help="one timeline per IP instead of one per (IP, origin)")
    build.add_argument("--ip-blocklist", default="",
                       help="comma separated IPs excluded from linking")
    build.add_argument("--domain-blocklist", default="",
                       help="comma separated domains excluded from linking")
    build.add_argument("--max-key-share", type=float, default=1.0,
                       help="a (property type, value) held by more than this share of "
                            "all alerts links nothing -- it is the sensor, not the "
                            "scenario; e.g. 0.5 blocks any key on over half the alerts. "
                            "1.0 (default) disables the filter")
    build.add_argument("--burst-merge", action="store_true",
                       help="merge repeats (same rule + same linking keys) into one node")
    build.add_argument("--burst-gap", type=float, default=10.0,
                       help="max seconds between repeats in one burst (with --burst-merge)")
    build.add_argument("--limit", type=int, default=None, help="read only the first N lines")
    build.add_argument("--out", default="reports",
                       help="root directory holding one sub-directory per run")
    build.add_argument("--run-name", default=None,
                       help="name for this run's directory (default: derived from "
                            "dataset, presets, config and timestamp)")
    build.add_argument("--no-index", action="store_true",
                       help="do not refresh <out>/index.md")
    build.add_argument("--no-plots", action="store_true")
    build.add_argument("--quiet", "-q", action="store_true",
                       help="suppress the progress indicator")
    build.add_argument("--draw-examples", type=int, default=3)
    build.add_argument("--node-schema", default=None, metavar="PATH",
                       help="use a schema written by `alertgraph fit-schema` instead of "
                            "fitting one on this dataset; required for runs that will be "
                            "combined")
    build.add_argument("--save-graphs", action="store_true",
                       help="also pickle the built graphs to graphs_<preset>.pkl.gz")
    build.add_argument("--no-compress", action="store_true",
                       help="with --save-graphs, write plain .pkl instead of .pkl.gz")
    build.add_argument("--no-vectorise", action="store_true",
                       help="skip node/edge vectors (faster, for topology-only runs)")
    fit = sub.add_parser(
        "fit-schema",
        help="fit one node feature schema across several datasets, so their "
             "graphs share a feature space",
    )
    fit.add_argument("datasets", nargs="+", help="JSONL alert files")
    fit.add_argument("--out", "-o", default="node_schema.json")
    fit.add_argument("--limit", type=int, default=None,
                     help="read only the first N lines of each file")
    fit.add_argument("--quiet", "-q", action="store_true")

    gen = sub.add_parser(
        "train-gen",
        help="train a graph embedding network so same-attack graphs are similar "
             "and benign/attack pairs are not",
    )
    gen.add_argument("sources", nargs="+",
                     help="one or more build run directories (or a graphs_<preset>.pkl.gz "
                          "inside one). Several are pooled into a single dataset, which "
                          "requires that they were built with the same --node-schema")
    gen.add_argument("--holdout-scenario", action="append", default=[], metavar="NAME",
                     help="repeatable; hold this whole scenario out of training and test "
                          "on it. Implies a cross-scenario split: train and val come from "
                          "the remaining files, test is these files entire")
    gen.add_argument("--p-cross-scenario", type=float, default=None, metavar="P",
                     help="share of training pairs whose two graphs come from different "
                          "scenario files (default 0.5 when several runs are pooled, and "
                          "unset -- draw freely -- for a single run)")
    gen.add_argument("--train-frac", type=float, default=None, metavar="F",
                     help="share of graphs (per class) for training; the rest of the "
                          "train/val share goes to val. Default 0.7 when several runs are "
                          "pooled with no --holdout-scenario (a 70/20/10 random split over "
                          "every file combined), else 0.6")
    gen.add_argument("--val-frac", type=float, default=None, metavar="F",
                     help="share of graphs (per class) for validation; default 0.2")
    gen.add_argument("--preset", default="minimal",
                     help="which graphs_<preset>.pkl.gz to read from a run directory")
    gen.add_argument("--max-benign", type=int, default=4000,
                     help="cap the benign graphs; they are ~98%% of every scenario")
    gen.add_argument("--max-attack", type=int, default=None,
                     help="cap each attack class as well")
    gen.add_argument("--max-nodes", type=int, default=None,
                     help="drop graphs larger than this many nodes")
    gen.add_argument("--exclude-class", action="append", default=[], metavar="LABEL",
                     help="repeatable; drop every graph of this attack class before "
                          "splitting, so it is in no split, gallery or table")
    gen.add_argument("--n-steps", type=int, default=2000)
    gen.add_argument("--batch-size", type=int, default=32, help="pairs per step")
    gen.add_argument("--lr", type=float, default=1e-3)
    gen.add_argument("--margin", type=float, default=1.0)
    gen.add_argument("--eval-every", type=int, default=100)
    gen.add_argument("--save-every", type=int, default=0, metavar="N",
                     help="also keep the weights every N steps, and score each as a "
                          "run of its own (<run-name>-step0005000) so a viewer "
                          "can compare them; default 0, only the best checkpoint")
    gen.add_argument("--no-eval-checkpoints", action="store_true",
                     help="save the --save-every checkpoints but do not score them; "
                          "`eval-gen --checkpoints` can do it later")
    gen.add_argument("--n-val-pairs", type=int, default=2000,
                     help="frozen pair set used to pick the best checkpoint")
    gen.add_argument("--n-test-pairs", type=int, default=4000,
                     help="frozen held-out pair set every embedding space is scored on")
    gen.add_argument("--p-benign-neg", type=float, default=0.7,
                     help="share of negative pairs drawn as (benign, attack); the rest "
                          "are (attack A, attack B)")
    gen.add_argument("--node-state-dim", type=int, default=64)
    gen.add_argument("--graph-rep-dim", type=int, default=128)
    gen.add_argument("--n-prop-layers", type=int, default=3)
    gen.add_argument("--aggregation", choices=("mean", "sum", "sqrt_n"), default="mean",
                     help="how node states are pooled into a graph vector; sum makes "
                          "the embedding norm scale with graph size")
    gen.add_argument("--node-update-type", choices=("gru", "mlp", "residual"), default="gru",
                     help="how each propagation layer updates node states from the "
                          "aggregated message; gru is highest-capacity, mlp/residual "
                          "are cheaper and less prone to overfitting")
    gen.add_argument("--threads", type=int, default=8, help="CPU threads for torch")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--no-standardise", action="store_true",
                     help="feed raw node/edge vectors instead of train-fitted z-scores")
    gen.add_argument("--out", default="reports")
    gen.add_argument("--run-name", default=None)
    gen.add_argument("--no-plots", action="store_true")
    gen.add_argument("--no-gallery-export", action="store_true",
                     help="skip gallery.npz, the training embeddings the dashboard "
                          "draws behind the held-out graphs; the metrics are "
                          "unaffected either way")
    gen.add_argument("--quiet", "-q", action="store_true")

    evaluate = sub.add_parser(
        "eval-gen",
        help="re-score a finished train-gen run from its saved model, without "
             "retraining it",
    )
    evaluate.add_argument("run", help="the gen-* run directory to rewrite in place")
    evaluate.add_argument("sources", nargs="+",
                          help="the same build run directories the run was trained on; "
                               "the split is re-derived from them and checked against "
                               "the stored report")
    evaluate.add_argument("--preset", default=None,
                          help="default: whatever the stored report recorded")
    evaluate.add_argument("--no-plots", action="store_true")
    evaluate.add_argument("--no-gallery-export", action="store_true")
    evaluate.add_argument("--checkpoints", nargs="*", type=int, default=None,
                          metavar="STEP",
                          help="score the run's --save-every checkpoints instead of "
                               "its best model, each into <run>-step<STEP>; with no "
                               "steps listed, every one saved")
    evaluate.add_argument("--quiet", "-q", action="store_true")

    explain = sub.add_parser(
        "explain-serve",
        help="answer perturbation-explanation requests for a finished gen run "
             "on stdin/stdout, one JSON object per line",
    )
    explain.add_argument("run", help="the gen-* run directory to explain against")
    explain.add_argument("--topk", type=int, default=8,
                         help="how many corpus neighbours each state reports")
    explain.add_argument("--cache-size", type=int, default=16,
                         help="how many subject graphs to keep; each is kilobytes, "
                              "but a miss re-reads the whole scenario pickle")
    explain.add_argument("--preset", default=None,
                         help="default: whatever the stored report recorded")

    hoods = sub.add_parser(
        "neighbourhoods",
        help="fit per-class kNN neighbourhoods on a gen run's corpus and score "
             "them on its held-out split",
    )
    hoods.add_argument("run", help="the gen-* run directory")
    hoods.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10],
                       help="kNN neighbour counts to sweep")
    hoods.add_argument("--q", type=float, nargs="+", default=[0.9, 0.95, 0.99],
                       help="radius quantiles to sweep")
    hoods.add_argument("--tol", type=float, default=0.5,
                       help="width of the fringe band, as a share of the radius")
    hoods.add_argument("--out", default=None,
                       help="default: <run>/neighbourhoods.json")

    member = sub.add_parser(
        "membership",
        help="score a gen run's held-out split against the class neighbourhoods "
             "fitted on its corpus, and print the result as JSON",
    )
    member.add_argument("run", help="the gen-* run directory")
    member.add_argument("--gallery", default=None,
                        help="fit the neighbourhoods on this gallery.npz instead of the "
                             "run's own corpus (a cleaned knowledge base's)")

    search = sub.add_parser(
        "explain-search",
        help="greedily delete alerts from every held-out attack graph inside its "
             "own kNN neighbourhood until it leaves, and write the walks as JSON",
    )
    search.add_argument("run", help="the gen-* run directory")
    search.add_argument("--max-frac", type=float, default=0.5,
                        help="stop after deleting this share of a graph's alerts")
    search.add_argument("--min-nodes", type=int, default=2,
                        help="never leave fewer alerts than this")
    search.add_argument("--limit", type=int, default=None,
                        help="walk only the first N graphs (for a quick look)")
    search.add_argument("--out", default=None,
                        help="default: <run>/explanations.json")
    search.add_argument("--quiet", action="store_true", help="no progress bar")

    planted = sub.add_parser(
        "explain-planted",
        help="merge random benign graphs into every training attack graph inside "
             "its own kNN neighbourhood, walk each merge out greedily, and count "
             "how many deletions hit the planted benign alerts",
    )
    planted.add_argument("run", help="the gen-* run directory")
    planted.add_argument("--draws", type=int, default=5,
                         help="benign graphs merged into each attack graph")
    planted.add_argument("--benign-nodes", type=int, default=3,
                         help="draw only benign graphs with exactly this many alerts")
    planted.add_argument("--max-frac", type=float, default=0.5,
                         help="stop after deleting this share of a merged graph's alerts")
    planted.add_argument("--min-nodes", type=int, default=2,
                         help="never leave fewer alerts than this")
    planted.add_argument("--n-random", type=int, default=10,
                         help="how many times to walk every merge at random for the baseline")
    planted.add_argument("--seed", type=int, default=0,
                         help="seeds the benign draws and the links, and with the run index each random baseline run")
    planted.add_argument("--limit", type=int, default=None,
                         help="use only N attack graphs, evenly spaced (for a quick look)")
    planted.add_argument("--out", default=None,
                         help="default: <run>/planted.json")
    planted.add_argument("--quiet", action="store_true", help="no progress bar")

    smallest = sub.add_parser(
        "explain-smallest",
        help="embed every single-alert deletion in every training graph and rank them "
             "by how little they move the graph in the embedding space",
    )
    smallest.add_argument("run", help="the gen-* run directory")
    smallest.add_argument("--top", type=int, default=100,
                          help="keep this many of the smallest changes")
    smallest.add_argument("--batch-size", type=int, default=512,
                          help="most graphs per forward pass")
    smallest.add_argument("--no-curve", action="store_true",
                          help="skip the silhouette curve over the changes, applied in order")
    smallest.add_argument("--min-nodes", type=int, default=1,
                          help="the curve never takes a graph below this many alerts")
    smallest.add_argument("--seed", type=int, default=0,
                          help="seeds the random orders the curve is compared with: "
                               "seed, seed+1, ...")
    smallest.add_argument("--n-random", type=int, default=10,
                          help="how many random orders to replay")
    smallest.add_argument("--out", default=None,
                          help="default: <run>/smallest.json")
    smallest.add_argument("--quiet", action="store_true", help="no progress bar")

    clean = sub.add_parser(
        "kb-clean",
        help="greedily delete alerts from the training attack graphs to maximise the "
             "classes' mean silhouette (frozen model), against random-deletion "
             "baselines; writes results/kb_cleaning/<run_id>/",
    )
    _kb_clean_arguments(clean)

    every = sub.add_parser(
        "run-experiments",
        help="run every missing experiment (explain-search, explain-planted, "
             "explain-smallest, kb-clean "
             "per objective) on every gen run, one at a time",
    )
    from .experiments import add_arguments as experiments_arguments
    experiments_arguments(every)

    return parser


def _kb_clean_arguments(parser: argparse.ArgumentParser) -> None:
    try:
        from .gen.kb_cleaning import add_arguments
    except ImportError:  # the optional `gen` extra is missing; say so when it is run
        parser.add_argument("rest", nargs=argparse.REMAINDER)
        return
    add_arguments(parser)


def _fit_schema(args) -> int:
    missing = [d for d in args.datasets if not Path(d).exists()]
    if missing:
        for path in missing:
            print(f"error: dataset not found: {path}", file=sys.stderr)
        return 2

    progress = Progress(enabled=not args.quiet)
    schema = NodeFeatureSchema()
    for path in args.datasets:
        # Property extraction is not needed to fit vocabularies, so this is
        # parse-only; one file is held at a time.
        alerts, _ = load_alerts(path, limit=args.limit, progress=progress)
        schema.partial_fit(alerts)
        schema.fitted_on.append(str(path))
        del alerts
    schema.finalize()
    out = schema.save(args.out)

    print(f"fitted on {len(args.datasets)} file(s), "
          f"{sum(schema._sources):,} alerts")
    print(f"  feature_dim : {schema.feature_dim}")
    print(f"  fingerprint : {schema.fingerprint}")
    for vocab in (schema.name_vocab, schema.resource_vocab, schema.group_vocab):
        print(f"  {vocab.name:<13}: {len(vocab.values)} values"
              + (" (capped)" if len(vocab.values) == vocab.max_size else ""))
    print(f"wrote {out.resolve()}")
    return 0


def _train_gen(args, argv: list[str] | None) -> int:
    # Imported here, not at module scope: torch and the vendored GMN code are an
    # optional extra, and `alertgraph build` must keep working without them.
    try:
        from .gen import GenConfig, run as run_gen
        from .gen.config import DataConfig, ModelConfig, PairConfig, TrainConfig
    except ImportError as exc:
        print(f"error: train-gen needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    pooled = len(args.sources) > 1
    # Half and half by default on a pooled run: both questions are wanted, and
    # drawing freely would make almost every pair cross-file simply because
    # there are more ways to pick two files than to pick one twice.
    p_cross = args.p_cross_scenario
    if p_cross is None and pooled:
        p_cross = 0.5

    # Pooling every file with nothing held out is the "all scenarios combined"
    # setting: a random split by graph over the lot, 70/20/10, rather than the
    # 60/20/20 a single run gets. Test is the smaller share because it is no
    # longer the hard question -- it shares scenario files with training.
    combined = pooled and not args.holdout_scenario
    train_frac = args.train_frac if args.train_frac is not None else (0.7 if combined else 0.6)
    val_frac = args.val_frac if args.val_frac is not None else 0.2

    config = GenConfig(
        data=DataConfig(
            max_benign=args.max_benign,
            max_attack=args.max_attack,
            max_nodes=args.max_nodes,
            exclude_classes=tuple(dict.fromkeys(args.exclude_class)),
            train_frac=train_frac,
            val_frac=val_frac,
            standardise=not args.no_standardise,
        ),
        pairs=PairConfig(p_benign_negative=args.p_benign_neg,
                         p_cross_scenario=p_cross),
        model=ModelConfig(
            node_state_dim=args.node_state_dim,
            graph_rep_dim=args.graph_rep_dim,
            n_prop_layers=args.n_prop_layers,
            aggregation_type=args.aggregation,
            node_update_type=args.node_update_type,
        ),
        training=TrainConfig(
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            margin=args.margin,
            eval_every=args.eval_every,
            save_every=args.save_every,
            n_val_pairs=args.n_val_pairs,
            n_test_pairs=args.n_test_pairs,
            n_threads=args.threads,
        ),
        seed=args.seed,
    )
    try:
        config.validate()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    progress = Progress(enabled=not args.quiet)
    command = "alertgraph " + " ".join(
        shlex.quote(a) for a in (argv if argv is not None else sys.argv[1:]))
    try:
        result = run_gen(
            args.sources, config, out_root=args.out, preset=args.preset,
            holdout_scenarios=args.holdout_scenario,
            name=args.run_name, make_plots=not args.no_plots,
            export_gallery=not args.no_gallery_export,
            eval_checkpoints=not args.no_eval_checkpoints,
            progress=progress, command=command,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_gen_summary(result.report))
    print(f"wrote {len(result.written)} artifacts to {result.run_dir.resolve()}")
    print(f"report: {(result.run_dir / 'report.md').resolve()}")
    return 0


def _eval_gen(args) -> int:
    """Re-run the evaluation half of a finished run.

    Training is the expensive part and none of it changes when a metric does,
    so a metric change costs minutes here rather than the hours a full retrain
    of every fold would.
    """
    try:
        from .gen.runner import reevaluate, score_checkpoints
    except ImportError as exc:
        print(f"error: eval-gen needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists():
        print(f"error: not a gen run directory (no report.json): {run_dir}",
              file=sys.stderr)
        return 2

    progress = Progress(enabled=not args.quiet)
    if args.checkpoints is not None:
        try:
            results = score_checkpoints(
                run_dir, args.sources, steps=args.checkpoints or None,
                preset=args.preset, make_plots=not args.no_plots,
                export_gallery=not args.no_gallery_export, progress=progress,
            )
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for result in results:
            print(f"wrote {result.run_dir.resolve()}")
        return 0

    try:
        result = reevaluate(
            run_dir, args.sources, preset=args.preset,
            make_plots=not args.no_plots,
            export_gallery=not args.no_gallery_export,
            progress=progress,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_gen_summary(result.report))
    print(f"rewrote {len(result.written)} artifacts in {result.run_dir.resolve()}")
    return 0


def format_gen_summary(report: dict) -> str:
    data, training = report["dataset"], report["training"]
    lines = [
        f"{report['run_name']}",
        f"  graphs      : {data['n_graphs']:,} "
        f"(train {data['split_sizes'][0]:,} / val {data['split_sizes'][1]:,} "
        f"/ test {data['split_sizes'][2]:,})",
        f"  features    : node {data['node_dim']}, edge {data['edge_dim']}, "
        f"schema {data['fingerprint']}",
        f"  training    : {training['n_steps']:,} steps in {training['elapsed_s']:.1f}s, "
        f"best val pair AUC {training['best_val_auc']:.4f} at step {training['best_step']:,}",
    ]

    scenarios = report.get("scenarios") or {}
    if scenarios:
        pairs = scenarios.get("training_pairs", {})
        lines += [
            f"  trained on  : {', '.join(scenarios['train'])}",
            f"  held out    : {', '.join(scenarios['holdout']) or 'nothing'}",
            f"  train pairs : {pairs.get('share_cross_file', 0):.0%} cross-file, "
            f"{1 - pairs.get('share_cross_file', 0):.0%} same-file "
            f"({sum(pairs.get('counts', {}).values()):,} drawn)",
        ]

    gallery = (report["spaces"].get("trained") or {}).get("gallery") or {}
    if gallery.get("available"):
        lines.append(
            f"  gallery     : {gallery['n_reference']:,} labelled training graphs "
            f"({gallery['n_reference_attacks']:,} attacks, "
            f"{len(gallery['gallery_attack_classes'])} classes), "
            f"split {gallery['split_kind']}")
        if gallery["split_kind"] != "by_scenario":
            lines.append("                (queries and corpus share scenario files -- "
                         "near-duplicate retrieval, not inference)")
        if gallery.get("classes_missing_from_gallery"):
            lines.append("  not findable: "
                         + ", ".join(gallery["classes_missing_from_gallery"])
                         + " (held out but absent from the corpus)")

    lines += [
        "",
        "  against the training corpus                |  within the held-out split",
        f"  {'space':<12} {'mAP':>8} {'P@1':>8} {'atkF1':>8} {'detAP':>8} {'coreAP':>8}  |"
        f" {'pair AUC':>9} {'same':>7} {'cross':>7} {'mAP':>7} {'detAP':>7}",
    ]
    nan = float("nan")
    for name, space in report["spaces"].items():
        g = space.get("gallery") or {}
        g_retrieval, g_knn, g_detection = (g.get("retrieval") or {},
                                           g.get("knn") or {},
                                           g.get("detection") or {})
        lines.append(
            f"  {name:<12} "
            f"{g_retrieval.get('macro_map', nan):>8.4f} "
            f"{g_retrieval.get('macro_p_at_1', nan):>8.4f} "
            f"{g_knn.get('attack_macro_f1', nan):>8.4f} "
            f"{g_detection.get('macro_average_precision', nan):>8.4f} "
            f"{g_detection.get('macro_average_precision_subset', nan):>8.4f}  |"
            f" {space['pairs'].get('auc_all', nan):>9.4f} "
            f"{space['pairs'].get('auc_same_file', nan):>7.4f} "
            f"{space['pairs'].get('auc_cross_file', nan):>7.4f} "
            f"{space['retrieval'].get('macro_map', nan):>7.4f} "
            f"{space['detection'].get('average_precision', nan):>7.4f}"
        )

    per_scenario = report["spaces"].get("trained", {}).get("per_scenario") or {}
    if per_scenario:
        lines += ["", f"  {'held-out scenario':<22} {'graphs':>8} {'attacks':>8} "
                      f"{'corpus mAP':>11} {'split mAP':>10} {'det AP':>8}"]
        for scenario, entry in per_scenario.items():
            corpus = (entry.get("gallery") or {}).get("retrieval") or {}
            lines.append(
                f"  {scenario:<22} {entry['n_graphs']:>8,} {entry['n_attacks']:>8,} "
                f"{corpus.get('macro_map', nan):>11.4f} "
                f"{entry.get('retrieval', {}).get('macro_map', nan):>10.4f} "
                f"{entry.get('detection', {}).get('average_precision', nan):>8.4f}"
            )
    core_rows = report["spaces"].get("trained", {}).get("core_neighbors") or []
    if core_rows:
        n_correct = sum(1 for r in core_rows if r["correct"])
        lines += ["", f"  core attacks vs nearest known attack in the corpus: "
                      f"{n_correct}/{len(core_rows)} land on their own class"]
        for r in core_rows:
            mark = "OK " if r["correct"] else "-- "
            lines.append(
                f"    {mark}{r['query_label']:<22} {r['query_scenario']}#{r['query_graph_id']:<6} "
                f"-> {r['nearest_label']:<22} {r['nearest_scenario']}#{r['nearest_graph_id']} "
                f"(d={r['distance']:.3f})"
            )

    lines.append("")
    lines.append(f"  {report['verdict']['headline']}")
    for line in report["verdict"]["detail"]:
        lines.append(f"    {line}")
    return "\n".join(lines)


def _csv_set(text: str) -> frozenset[str]:
    return frozenset(x.strip() for x in text.split(",") if x.strip())


def _explain_serve(args) -> int:
    # Same lazy guard as `train-gen`: the explainer runs the model, so it needs
    # the optional extras that `alertgraph build` deliberately does without.
    try:
        from .gen.explain import ExplainSession, serve
    except ImportError as exc:
        print(f"error: explain-serve needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists():
        print(f"error: not a gen run directory: {run_dir}", file=sys.stderr)
        return 2
    try:
        session = ExplainSession(run_dir, topk=args.topk,
                                 cache_size=args.cache_size, preset=args.preset)
    except (OSError, ValueError, KeyError) as exc:
        # Fail before the first request rather than answering it with an error:
        # a missing gallery.npz is a broken deployment, not a bad question.
        print(f"error: could not open {run_dir}: {exc}", file=sys.stderr)
        return 2
    return serve(session)


def _membership(args) -> int:
    import json

    from .gen.neighbourhood import held_out_membership

    run_dir = Path(args.run)
    gallery = Path(args.gallery) if args.gallery else run_dir / "gallery.npz"
    if not gallery.exists() or not (run_dir / "embeddings.npz").exists():
        print(f"error: no {gallery} or {run_dir / 'embeddings.npz'}", file=sys.stderr)
        return 2
    json.dump(held_out_membership(run_dir, gallery=gallery), sys.stdout, separators=(",", ":"), allow_nan=False)
    sys.stdout.write("\n")
    return 0


def _explain_search(args) -> int:
    try:
        from .gen.explain import ExplainSession
        from .gen.search import format_summary, search, write
    except ImportError as exc:
        print(f"error: explain-search needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists() or not (run_dir / "embeddings.npz").exists():
        print(f"error: {run_dir} is not a gen run with held-out embeddings", file=sys.stderr)
        return 2
    session = ExplainSession(run_dir)
    try:
        result = search(session, max_frac=args.max_frac, min_nodes=args.min_nodes,
                        limit=args.limit, progress=Progress(enabled=not args.quiet))
    finally:
        session.close()
    out = Path(args.out) if args.out else run_dir / "explanations.json"
    write(result, out)
    print(format_summary(result))
    print(f"\n  wrote {out}")
    return 0


def _explain_planted(args) -> int:
    try:
        from .gen.explain import ExplainSession
        from .gen.planted import format_summary, planted_search, write
    except ImportError as exc:
        print(f"error: explain-planted needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists() or not (run_dir / "gallery.npz").exists():
        print(f"error: {run_dir} is not a gen run with a training corpus", file=sys.stderr)
        return 2
    session = ExplainSession(run_dir)
    try:
        result = planted_search(session, draws=args.draws, benign_nodes=args.benign_nodes,
                                max_frac=args.max_frac, min_nodes=args.min_nodes,
                                seed=args.seed, limit=args.limit, n_random=args.n_random,
                                progress=Progress(enabled=not args.quiet))
    finally:
        session.close()
    out = Path(args.out) if args.out else run_dir / "planted.json"
    write(result, out)
    print(format_summary(result))
    print(f"\n  wrote {out}")
    return 0


def _explain_smallest(args) -> int:
    try:
        from .gen.explain import ExplainSession
        from .gen.smallest import format_summary, smallest_changes, write
    except ImportError as exc:
        print(f"error: explain-smallest needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2

    run_dir = Path(args.run)
    if not (run_dir / "report.json").exists() or not (run_dir / "gallery.npz").exists():
        print(f"error: {run_dir} is not a gen run with a training corpus", file=sys.stderr)
        return 2
    session = ExplainSession(run_dir)
    try:
        result = smallest_changes(session, top=args.top, batch_size=args.batch_size,
                                  curve=not args.no_curve, min_nodes=args.min_nodes,
                                  seed=args.seed, n_random=args.n_random,
                                  progress=Progress(enabled=not args.quiet))
    finally:
        session.close()
    out = Path(args.out) if args.out else run_dir / "smallest.json"
    write(result, out)
    print(format_summary(result))
    print(f"\n  wrote {out}")
    return 0


def _kb_clean(args) -> int:
    try:
        from .gen.kb_cleaning import run_from_args
    except ImportError as exc:
        print(f"error: kb-clean needs the optional extras: {exc}\n"
              "  uv pip install --python .venv/bin/python -e '.[gen]'", file=sys.stderr)
        return 2
    return run_from_args(args)


def _neighbourhoods(args) -> int:
    import json

    from .gen.neighbourhood import report, summarise

    run_dir = Path(args.run)
    if not (run_dir / "gallery.npz").exists() or not (run_dir / "embeddings.npz").exists():
        print(f"error: {run_dir} has no gallery.npz and embeddings.npz", file=sys.stderr)
        return 2
    result = report(run_dir, ks=tuple(args.k), qs=tuple(args.q), tol=args.tol)
    out = Path(args.out) if args.out else run_dir / "neighbourhoods.json"
    out.write_text(json.dumps(result, indent=1))
    print(summarise(result))
    print(f"\n  wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fit-schema":
        return _fit_schema(args)
    if args.command == "train-gen":
        return _train_gen(args, argv)
    if args.command == "eval-gen":
        return _eval_gen(args)
    if args.command == "explain-serve":
        return _explain_serve(args)
    if args.command == "neighbourhoods":
        return _neighbourhoods(args)
    if args.command == "explain-search":
        return _explain_search(args)
    if args.command == "explain-planted":
        return _explain_planted(args)
    if args.command == "explain-smallest":
        return _explain_smallest(args)
    if args.command == "membership":
        return _membership(args)
    if args.command == "kb-clean":
        return _kb_clean(args)
    if args.command == "run-experiments":
        from .experiments import main as run_experiments
        return run_experiments(args)
    if args.command != "build":  # pragma: no cover - argparse enforces this
        return 2

    dataset = Path(args.dataset)
    if not dataset.exists():
        print(f"error: dataset not found: {dataset}", file=sys.stderr)
        return 2

    properties = PropertyConfig(
        ip_origins=_csv_set(args.ip_origins),
        ip_origin_in_key=not args.merge_ip_origins,
        ip_blocklist=_csv_set(args.ip_blocklist),
        domain_blocklist=_csv_set(args.domain_blocklist),
    )
    config = AlertGraphConfig(
        time_cutoff=args.time_cutoff,
        min_size=args.min_size,
        max_size=args.max_size,
        oversize_policy=args.oversize_policy,
        max_key_share=args.max_key_share,
        burst_merge=args.burst_merge,
        burst_gap=args.burst_gap,
        properties=properties,
    )
    try:
        config.validate()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    presets = tuple(dict.fromkeys(args.preset)) if args.preset else DEFAULT_PRESETS

    schema = None
    if args.node_schema:
        try:
            schema = NodeFeatureSchema.load(args.node_schema)
        except (OSError, ValueError) as exc:
            print(f"error: could not load node schema: {exc}", file=sys.stderr)
            return 2

    progress = Progress(enabled=not args.quiet)
    result = run(
        dataset,
        presets=presets,
        config=config,
        feature_config=FeatureConfig(),
        limit=args.limit,
        vectorise=not args.no_vectorise,
        progress=progress,
        schema=schema,
    )
    print(format_summary(result.reports, result.dataset))

    run_dir = resolve_run_dir(args.out, dataset, config, presets, run_name=args.run_name)
    written = write_artifacts(
        result, run_dir, make_plots=not args.no_plots,
        draw_examples=args.draw_examples, run_name=run_dir.name, progress=progress,
        save_graphs_to_disk=args.save_graphs, compress_graphs=not args.no_compress,
    )
    print(f"wrote {len(written)} artifacts to {run_dir.resolve()}")
    print(f"report: {(run_dir / 'report.md').resolve()}")
    if not args.no_index:
        index = write_index(Path(args.out))
        print(f"index : {index.resolve()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
