"""Run every experiment on every gen run: `alertgraph run-experiments`.

For each `gen-*` run under the reports tree, works out which of the greedy
explanation walks, the planted alerts, the smallest changes to the knowledge
base and the knowledge-base cleanings (one
per objective) are missing, and runs those one at a time, each as its own
`alertgraph` subprocess -- the same commands a viewer would start for a single
run, with the same default budgets, so every run is scored alike.

A cleaning counts as done only when one with the same objective and budget
has finished (its `ui.json` is written last), so one run by hand with other
settings does not stand in for the standard one.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

RUN_PREFIX = "gen-"
KINDS = ("search", "planted", "smallest", "kb")
OBJECTIVES = ("mean", "balanced", "dbcv")

NAMES = {"search": "explain-search", "planted": "explain-planted",
         "smallest": "explain-smallest", "kb": "kb-clean"}

# Fixed defaults, matching the single-run CLI commands, so results agree.
SEARCH_BUDGET = {"max_frac": 0.5, "min_nodes": 2}
PLANTED_BUDGET = {"draws": 5, "max_frac": 0.5, "min_nodes": 2}
SMALLEST_BUDGET = {"top": 100}
KB_BUDGET = {"seeds": 20, "continue_steps": 200, "max_removal_frac": 0.5, "min_nodes": 2}


@dataclass
class Task:
    run: Path
    kind: str
    objective: str | None = None
    args: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        what = NAMES[self.kind]
        return f"{what}{f' ({self.objective})' if self.objective else ''} {self.run.name}"


def gen_runs(reports: Path) -> list[Path]:
    """Every scorable gen run, oldest name first so a sweep reads in order."""
    return sorted(
        p for p in reports.glob(f"{RUN_PREFIX}*")
        if (p / "report.json").is_file() and (p / "gallery.npz").is_file()
        and (p / "embeddings.npz").is_file()
    )


def finished_cleanings(kb_root: Path) -> dict[str, list[dict]]:
    """Each gen run's finished cleanings, as their stored `config` blocks."""
    out: dict[str, list[dict]] = {}
    if not kb_root.is_dir():
        return out
    for d in kb_root.iterdir():
        if not (d / "ui.json").is_file() or not (d / "config.json").is_file():
            continue
        try:
            record = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            continue
        out.setdefault(record.get("gen_run"), []).append(record.get("config") or {})
    return out


def _same_cleaning(config: dict, objective: str) -> bool:
    if (config.get("objective") or "mean") != objective:
        return False
    return all(config.get(key) == value for key, value in KB_BUDGET.items())


def plan(reports: Path, kb_root: Path, *, runs: list[Path] | None = None,
         kinds=KINDS, objectives=OBJECTIVES, force: bool = False) -> list[Task]:
    """The experiments still to run, in the order they will run."""
    cleanings = finished_cleanings(kb_root)
    tasks: list[Task] = []
    for run in runs if runs is not None else gen_runs(reports):
        if "search" in kinds and (force or not (run / "explanations.json").is_file()):
            tasks.append(Task(run, "search", args=[
                "--max-frac", str(SEARCH_BUDGET["max_frac"]),
                "--min-nodes", str(SEARCH_BUDGET["min_nodes"])]))
        if "planted" in kinds and (force or not (run / "planted.json").is_file()):
            tasks.append(Task(run, "planted", args=[
                "--draws", str(PLANTED_BUDGET["draws"]),
                "--max-frac", str(PLANTED_BUDGET["max_frac"]),
                "--min-nodes", str(PLANTED_BUDGET["min_nodes"])]))
        if "smallest" in kinds and (force or not (run / "smallest.json").is_file()):
            tasks.append(Task(run, "smallest", args=["--top", str(SMALLEST_BUDGET["top"])]))
        if "kb" in kinds:
            done = cleanings.get(run.name, [])
            for objective in objectives:
                if not force and any(_same_cleaning(c, objective) for c in done):
                    continue
                run_id = f"{run.name}__{objective}"
                if (kb_root / run_id / "ui.json").exists():
                    # Taken by a cleaning with other settings: fall back to a timestamp.
                    run_id = f"{run_id}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
                tasks.append(Task(run, "kb", objective, args=[
                    "--objective", objective,
                    "--seeds", str(KB_BUDGET["seeds"]),
                    "--continue-steps", str(KB_BUDGET["continue_steps"]),
                    "--max-removal-frac", str(KB_BUDGET["max_removal_frac"]),
                    "--min-nodes", str(KB_BUDGET["min_nodes"]),
                    "--run-id", run_id,
                    "--out", str(kb_root)]))
    # One kind across every run before the next, cheapest first: whole columns
    # of the comparison fill in early, and the slow cleanings come last.
    order = {kind: i for i, kind in enumerate(KINDS)}
    rank = {objective: i for i, objective in enumerate(OBJECTIVES)}
    return sorted(tasks, key=lambda t: (order[t.kind], rank.get(t.objective, -1)))


def command(task: Task) -> list[str]:
    name = NAMES[task.kind]
    return [sys.executable, "-m", "alertgraph.cli", name, str(task.run), *task.args]


def run_all(tasks: list[Task], *, stop_on_error: bool = False) -> int:
    """Run the tasks one at a time; their output passes straight through."""
    failed: list[Task] = []
    started = time.time()
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task.label}", file=sys.stderr, flush=True)
        code = subprocess.call(command(task))
        if code != 0:
            failed.append(task)
            print(f"[{i}/{len(tasks)}] failed with {code}: {task.label}", file=sys.stderr, flush=True)
            if stop_on_error:
                break
    minutes = (time.time() - started) / 60
    print(f"done: {len(tasks) - len(failed)} of {len(tasks)} experiments in {minutes:.1f} min",
          file=sys.stderr, flush=True)
    for task in failed:
        print(f"  failed: {task.label}", file=sys.stderr)
    return 1 if failed else 0


def add_arguments(parser) -> None:
    parser.add_argument("runs", nargs="*",
                        help="gen-* run directories (default: every one under --reports)")
    parser.add_argument("--reports", default="reports", help="the reports tree (reports)")
    parser.add_argument("--results", default="results",
                        help="the results tree; cleanings go to <results>/kb_cleaning (results)")
    parser.add_argument("--only", nargs="+", choices=KINDS, default=list(KINDS),
                        help="which experiments to run (all)")
    parser.add_argument("--objectives", nargs="+", choices=OBJECTIVES, default=list(OBJECTIVES),
                        help="kb-clean objectives (all three)")
    parser.add_argument("--force", action="store_true",
                        help="rerun experiments that are already done")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="stop at the first failure instead of carrying on")
    parser.add_argument("--dry-run", action="store_true", help="list what would run, and stop")


def main(args) -> int:
    reports = Path(args.reports)
    kb_root = Path(args.results) / "kb_cleaning"
    runs = [Path(r) for r in args.runs] or None
    tasks = plan(reports, kb_root, runs=runs, kinds=tuple(args.only),
                 objectives=tuple(args.objectives), force=args.force)
    if not tasks:
        print("nothing to run: every experiment is done on every run", file=sys.stderr)
        return 0
    print(f"{len(tasks)} experiment(s) to run:", file=sys.stderr)
    for task in tasks:
        print(f"  {task.label}", file=sys.stderr)
    if args.dry_run:
        return 0
    return run_all(tasks, stop_on_error=args.stop_on_error)
