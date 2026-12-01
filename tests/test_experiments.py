import json

from alertgraph.experiments import KB_BUDGET, plan


def _run(reports, name, *files):
    run = reports / name
    run.mkdir(parents=True)
    for f in ("report.json", "gallery.npz", "embeddings.npz", *files):
        (run / f).write_text("{}")
    return run


def _cleaning(kb_root, run_id, gen_run, finished=True, **config):
    d = kb_root / run_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"gen_run": gen_run, "config": {**KB_BUDGET, **config}}))
    if finished:
        (d / "ui.json").write_text("{}")


def test_plan_lists_only_what_is_missing(tmp_path):
    reports, kb_root = tmp_path / "reports", tmp_path / "results" / "kb_cleaning"
    _run(reports, "gen-a", "explanations.json", "planted.json", "smallest.json")
    _run(reports, "gen-b")
    (reports / "gen-unscorable").mkdir()  # no corpus: skipped
    _cleaning(kb_root, "gen-a__x", "gen-a", objective=None)            # mean, by default
    _cleaning(kb_root, "gen-a__y", "gen-a", objective="balanced", seeds=50)  # other budget
    _cleaning(kb_root, "gen-a__z", "gen-a", objective="dbcv", finished=False)

    labels = [t.label for t in plan(reports, kb_root)]
    assert labels == [
        "explain-search gen-b",
        "explain-planted gen-b",
        "explain-smallest gen-b",
        "kb-clean (mean) gen-b",
        "kb-clean (balanced) gen-a",
        "kb-clean (balanced) gen-b",
        "kb-clean (dbcv) gen-a",
        "kb-clean (dbcv) gen-b",
    ]


def test_plan_names_cleanings_by_objective_and_avoids_taken_ids(tmp_path):
    reports, kb_root = tmp_path / "reports", tmp_path / "results" / "kb_cleaning"
    _run(reports, "gen-a", "explanations.json", "planted.json", "smallest.json")
    _cleaning(kb_root, "gen-a__mean", "gen-a", objective="mean", seeds=5)

    tasks = {t.objective: t for t in plan(reports, kb_root, objectives=("mean", "dbcv"))}
    run_id = lambda t: t.args[t.args.index("--run-id") + 1]
    assert run_id(tasks["dbcv"]) == "gen-a__dbcv"
    assert run_id(tasks["mean"]).startswith("gen-a__mean-")
    assert plan(reports, kb_root, kinds=("search",)) == []
