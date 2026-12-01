"""Knowledge-base cleaning, end to end against a real tiny run."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.data import encode_graph  # noqa: E402
from alertgraph.gen.kb_cleaning import (  # noqa: E402
    KBCleanConfig,
    budget_for,
    cleaned_graph,
    load_kb,
    run,
)
from alertgraph.gen.explain import ExplainSession, apply_deletions  # noqa: E402
from alertgraph.io import load_graphs  # noqa: E402
from tests.test_gen_explain import gen_run  # noqa: E402,F401


def config(tmp_path, **overrides) -> KBCleanConfig:
    base = dict(seeds=2, verify_every=1, metrics_every=2, continue_steps=3,
                out=str(tmp_path / "results"), run_id="t", device="cpu", plots=True)
    base.update(overrides)
    return KBCleanConfig(**base)


@pytest.fixture(scope="module")
def cleaned(gen_run, tmp_path_factory):  # noqa: F811
    tmp = tmp_path_factory.mktemp("kb")
    summary, out = run(gen_run, config(tmp))
    return summary, out


def test_budget_matches_the_explanation_searches():
    assert budget_for(2, 0.5, 2) == 0
    assert budget_for(3, 0.5, 2) == 1
    assert budget_for(5, 0.5, 2) == 2
    assert budget_for(144, 0.5, 2) == 72


def test_writes_every_output(cleaned):
    _, out = cleaned
    for name in ("config.json", "summary.json", "steps.csv", "graphs.csv", "rules.csv",
                 "ui.json", "plots/silhouette_curve.png", "plots/per_class_curves.png",
                 "plots/frac_removed_hist.png", "plots/pca_before_after.png",
                 "cleaned/gallery.npz"):
        assert (out / name).exists(), name
    assert list((out / "cleaned").glob("graphs_*.pkl.gz"))
    record = json.loads((out / "config.json").read_text())
    assert record["gen_run"] and "commit" in record["git"]
    assert not list(out.glob("*.tex")) and not (out / "summary.md").exists()


def test_greedy_improves_until_it_stops(cleaned):
    summary, out = cleaned
    steps = list(csv.DictReader((out / "steps.csv").open()))
    t_stop = summary["greedy"]["t_stop"]
    improving = [s for s in steps if s["phase"] == "improve"]
    assert len(improving) == t_stop
    assert all(float(s["delta"]) > 1e-6 for s in improving)
    m = summary["metrics"]
    if t_stop:
        assert m["greedy"]["silhouette"] > m["original"]["silhouette"]
    assert summary["verification"]["max_abs_gap"] <= 1e-6
    assert summary["verification"]["max_predicted_vs_applied"] <= 1e-9


def test_constraints_hold_per_graph(cleaned):
    _, out = cleaned
    for row in csv.DictReader((out / "graphs.csv").open()):
        n0, removed = int(row["n_nodes_orig"]), int(row["nodes_removed"])
        assert removed <= int(np.floor(0.5 * n0))
        assert n0 - removed >= 2
        assert removed == len(row["removed_nodes"].split())


def test_matched_baseline_takes_as_many_per_graph(gen_run, tmp_path):  # noqa: F811
    """Run the pieces directly so the per-seed deletions are visible."""
    from alertgraph.gen.kb_cleaning import greedy_clean, random_baseline

    cfg = config(tmp_path, continue_steps=0)
    session = ExplainSession(gen_run)
    try:
        graphs, _ = load_kb(session, cfg)
        classes = sorted({kg.label for kg in graphs})
        y = np.asarray([classes.index(kg.label) for kg in graphs])
        greedy = greedy_clean(session, graphs, y, classes, cfg)
        index = {(kg.scenario, kg.graph_id): i for i, kg in enumerate(graphs)}
        sequence = [index[(s["scenario"], s["graph_id"])] for s in greedy.steps]
        for kind in ("matched", "global"):
            b = random_baseline(kind, session, graphs, greedy.Z0, y, len(classes), sequence,
                                greedy.t_stop, cfg)
            for deleted in b.deleted_stop:
                if kind == "matched":
                    assert [len(d) for d in deleted] == [len(d) for d in greedy.deleted_stop]
                assert sum(map(len, deleted)) == greedy.t_stop
                for kg, d in zip(graphs, deleted):
                    assert len(d) <= kg.budget and len(set(d)) == len(d)
    finally:
        session.close()


def test_same_seed_same_run(gen_run, tmp_path):  # noqa: F811
    a, _ = run(gen_run, config(tmp_path, run_id="a", plots=False))
    b, _ = run(gen_run, config(tmp_path, run_id="b", plots=False))
    out = tmp_path / "results"
    assert (out / "a" / "steps.csv").read_text() == (out / "b" / "steps.csv").read_text()
    assert a["metrics"] == b["metrics"]


def test_cleaned_graphs_round_trip(cleaned, gen_run):  # noqa: F811
    _, out = cleaned
    graphs = load_graphs(next((out / "cleaned").glob("graphs_*.pkl.gz")))
    with np.load(out / "cleaned" / "gallery.npz") as data:
        Z, n_nodes = data["emb_trained"], data["n_nodes"]
    assert len(graphs) == len(Z)
    session = ExplainSession(gen_run)
    try:
        for H, z, n in zip(graphs, Z, n_nodes):
            assert H.number_of_nodes() == n
            assert sorted(H.nodes) == list(range(n))
            got = session.embed([encode_graph(H)])[0]
            np.testing.assert_allclose(got, z, atol=1e-4)
    finally:
        session.close()


def test_cleaned_graph_matches_apply_deletions(gen_run, tmp_path):  # noqa: F811
    """The nx rewiring is the same surgery as the encoded one."""
    session = ExplainSession(gen_run)
    try:
        graphs, _ = load_kb(session, config(tmp_path))
        kg = max(graphs, key=lambda k: k.n0)
        deleted = [1, kg.n0 - 2]
        expected = apply_deletions(kg.encoded, deleted)
        got = encode_graph(cleaned_graph(kg, deleted))
        np.testing.assert_array_equal(got.x, expected.x)
        key = lambda g: sorted(zip(g.src.tolist(), g.dst.tolist(), map(tuple, g.edge_attr.tolist())))  # noqa: E731
        assert key(got) == key(expected)
    finally:
        session.close()


def overlapping_embedder(dim: int):
    """Classes that overlap until alerts are deleted.

    The tiny run's classes are perfectly apart (silhouette 1), so nothing can
    improve there. This stands in for the model: a class centre read off the
    node features, plus a per-graph offset that shrinks as the graph loses
    alerts -- so deleting from the graphs that stray towards the other class
    is exactly what pays.
    """
    proj = np.random.default_rng(0).normal(size=(64, dim))

    def embed(self, graphs):
        out = []
        for g in graphs:
            centre = np.resize(g.x.mean(0), 64) @ proj
            centre = centre / (np.linalg.norm(centre) + 1e-9)
            noise = np.random.default_rng(int(g.graph_id) + 1).normal(size=dim)
            out.append(centre + 1.5 * noise * (g.n_nodes - 1) / 4)
        return np.asarray(out, np.float32)

    return embed


def test_greedy_improves_on_overlapping_classes(gen_run, tmp_path, monkeypatch):  # noqa: F811
    dim = int(np.load(gen_run / "gallery.npz")["emb_trained"].shape[1])
    monkeypatch.setattr(ExplainSession, "embed", overlapping_embedder(dim))
    summary, out = run(gen_run, config(tmp_path, run_id="overlap", seeds=3, continue_steps=2))
    m = summary["metrics"]
    assert summary["greedy"]["t_stop"] > 0
    assert m["greedy"]["silhouette"] > m["original"]["silhouette"] + 0.01
    # This embedder reads only a graph's size, so which alert goes makes no
    # difference and the matched baseline can only tie; the global one, which
    # also picks the graphs, cannot do better than the greedy.
    assert m["matched"]["silhouette"]["mean"] == pytest.approx(m["greedy"]["silhouette"])
    assert m["greedy"]["silhouette"] > m["global"]["silhouette"]["mean"]
    steps = list(csv.DictReader((out / "steps.csv").open()))
    improving = [s for s in steps if s["phase"] == "improve"]
    assert len(improving) == summary["greedy"]["t_stop"]
    assert all(float(s["delta"]) > 1e-6 for s in improving)
    assert all(float(a["silhouette_after"]) == pytest.approx(float(b["silhouette_before"]))
               for a, b in zip(steps, steps[1:]))
    assert summary["verification"]["max_abs_gap"] <= 1e-6
    for row in csv.DictReader((out / "graphs.csv").open()):
        n0, removed = int(row["n_nodes_orig"]), int(row["nodes_removed"])
        assert removed <= n0 // 2 and n0 - removed >= 2


def test_balanced_objective_is_what_improves(gen_run, tmp_path, monkeypatch):  # noqa: F811
    dim = int(np.load(gen_run / "gallery.npz")["emb_trained"].shape[1])
    monkeypatch.setattr(ExplainSession, "embed", overlapping_embedder(dim))
    summary, out = run(gen_run, config(tmp_path, run_id="balanced", objective="balanced",
                                       seeds=2, continue_steps=1))
    assert summary["objective"] == "balanced"
    m = summary["metrics"]
    assert m["greedy"]["silhouette_balanced"] > m["original"]["silhouette_balanced"] + 0.01
    steps = list(csv.DictReader((out / "steps.csv").open()))
    improving = [s for s in steps if s["phase"] == "improve"]
    assert len(improving) == summary["greedy"]["t_stop"] > 0
    # The search's own number is the class-balanced one.
    for s in steps:
        assert float(s["silhouette_after"]) == pytest.approx(float(s["silhouette_balanced_after"]))
    ui = json.loads((out / "ui.json").read_text())
    assert ui["curves"]["objective"] == "balanced"
    assert ui["curves"]["greedy"]["mean"] == ui["curves"]["greedy"]["balanced"]
    assert summary["verification"]["max_abs_gap"] <= 1e-6


def test_objective_is_validated(tmp_path):
    with pytest.raises(ValueError):
        config(tmp_path, objective="median").validate()
    config(tmp_path, objective="dbcv").validate()


def test_dbcv_objective_is_what_improves(gen_run, tmp_path, monkeypatch):  # noqa: F811
    from alertgraph.gen.dbcv import dbcv_reference

    dim = int(np.load(gen_run / "gallery.npz")["emb_trained"].shape[1])
    monkeypatch.setattr(ExplainSession, "embed", overlapping_embedder(dim))
    summary, out = run(gen_run, config(tmp_path, run_id="dbcv", objective="dbcv",
                                       seeds=2, continue_steps=1))
    assert summary["objective"] == "dbcv"
    m = summary["metrics"]
    assert m["greedy"]["dbcv"] > m["original"]["dbcv"]
    steps = list(csv.DictReader((out / "steps.csv").open()))
    improving = [s for s in steps if s["phase"] == "improve"]
    assert len(improving) == summary["greedy"]["t_stop"] > 0
    assert all(float(s["delta"]) > 1e-6 for s in improving)
    for s in steps:
        assert float(s["silhouette_after"]) == pytest.approx(float(s["dbcv_after"]))
    # The search's DBCV at its optimum is the reference implementation's.
    assert summary["verification"]["dbcv_vs_reference"] < 1e-9
    ui = json.loads((out / "ui.json").read_text())
    assert ui["curves"]["greedy"]["mean"] == ui["curves"]["greedy"]["dbcv"]
    assert len(ui["curves"]["matched"]["dbcv"]["mean"]) == len(ui["curves"]["greedy"]["dbcv"])
    # Seeds' DBCV at the optimum agrees with recomputing it from their embeddings.
    with np.load(out / "cleaned" / "gallery.npz") as data:
        labels = data["labels"]
        Z = data["emb_trained"].astype(np.float64)
    classes = sorted(set(labels.tolist()))
    y = np.asarray([classes.index(x) for x in labels])
    assert dbcv_reference(Z, y)[0] == pytest.approx(m["greedy"]["dbcv"], abs=1e-6)


def test_every_run_reports_dbcv(cleaned):
    summary, _ = cleaned
    for state in ("original", "greedy"):
        assert summary["metrics"][state]["dbcv"] is not None
    assert "mean" in summary["metrics"]["matched"]["dbcv"]
