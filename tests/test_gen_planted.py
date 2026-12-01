"""Planted unrelated alerts, against a real tiny run."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.planted import (  # noqa: E402
    merge,
    planted_search,
    random_walks,
    summarise,
    summarise_random,
    training_inside,
)
from alertgraph.gen.search import greedy_walk  # noqa: E402
from tests.test_gen_explain import an_attack_subject, gen_run, session  # noqa: E402,F401

# Every graph in the tiny run is a chain of five alerts.
BENIGN_NODES = 5


def two_subjects(session):  # noqa: F811
    corpus = session.corpus
    a_row = int(np.flatnonzero(corpus.labels != "benign")[0])
    b_row = int(np.flatnonzero(corpus.labels == "benign")[0])
    return (session.subject(str(corpus.scenarios[a_row]), int(corpus.graph_ids[a_row])),
            session.subject(str(corpus.scenarios[b_row]), int(corpus.graph_ids[b_row])))


def test_merge_puts_b_after_a_and_links_a_to_b(session):  # noqa: F811
    a, b = two_subjects(session)
    merged, links = merge(a, b, np.random.default_rng(0))
    na, nb = a.encoded.n_nodes, b.encoded.n_nodes
    graph = merged.encoded
    assert graph.n_nodes == na + nb
    assert graph.n_edges == a.encoded.n_edges + b.encoded.n_edges + 2
    assert (graph.src < graph.dst).all()  # still a DAG the deletion rewiring accepts
    np.testing.assert_array_equal(graph.x[:na], a.encoded.x)
    np.testing.assert_array_equal(graph.x[na:], b.encoded.x)
    assert [n["origin"] for n in merged.nodes] == ["A"] * na + ["B"] * nb
    assert [n["node"] for n in merged.nodes] == list(range(na + nb))
    assert len({link["src"] for link in links}) == 2
    assert len({link["dst"] for link in links}) == 2
    for link, attr in zip(links, graph.edge_attr[-2:]):
        assert link["src"] < na <= link["dst"]
        # Each link is a copy of a real edge of B.
        assert any(np.array_equal(attr, row) for row in b.encoded.edge_attr)
    assert merged.label == a.label


def test_training_selection_leaves_the_graph_itself_out(session):  # noqa: F811
    hoods = session.neighbourhoods
    for entry in training_inside(session):
        assert entry["label"] != "benign"
        ratios = hoods.ratios(session.corpus.embeddings[entry["row"]][None],
                              exclude_row=entry["row"])
        assert ratios[0, hoods.classes.index(entry["label"])] <= 1.0


def test_search_counts_where_every_deletion_came_from(session):  # noqa: F811
    result = planted_search(session, draws=3, benign_nodes=BENIGN_NODES,
                            max_frac=1.0, min_nodes=1, n_random=4)
    json.dumps(result, allow_nan=False)
    merges = result["merges"]
    assert len(merges) == 3 * result["config"]["n_picked"]
    for m in merges:
        assert (m["merged_ratio"] is not None and m["merged_ratio"] <= 1.0) == m["kept"]
        if not m["kept"]:
            assert "steps" not in m
            continue
        assert m["n_from_a"] + m["n_from_b"] == m["n_deleted"]
        for step in m["steps"]:
            assert step["origin"] == ("A" if step["node"] < m["n_a"] else "B")
        if m["ideal"]:
            assert m["n_from_b"] == 0 and m["exit_fringe_step"] <= m["n_a"]
        # The random walks keep the greedy walk's budget and stop.
        assert len(m["random"]) == 4
        for r in m["random"]:
            assert r["n_from_a"] + r["n_from_b"] == r["n_deleted"] == len(r["origins"])
            assert r["n_deleted"] <= m["n_a"] + m["n_b"] - 1
            assert (r["stop"] == "exit_fringe") == (r["exit_fringe_step"] is not None)
            if r["stop"] != "exit_fringe":
                assert r["final_ratio"] is None or r["final_ratio"] <= 1.0 + session.neighbourhoods.tol
    summary = result["summary"]["all"]
    if summary["n_walks"]:  # the tiny run's regions may discard every merge
        assert summary["random"]["n_runs"] == 4
    assert summary["n_merged"] == len(merges)
    assert summary["n_walks"] + summary["n_discarded"] == len(merges)
    assert summary["deleted_a"] == sum(m.get("n_from_a", 0) for m in merges)


def test_the_same_seed_draws_the_same_merges(session):  # noqa: F811
    def draws(seed):
        result = planted_search(session, draws=2, benign_nodes=BENIGN_NODES, seed=seed, limit=3)
        return [(m["b"]["graph_id"], [(l["src"], l["dst"]) for l in m["links"]])
                for m in result["merges"]]

    assert draws(0) == draws(0)


def walks_of(session, seeds, **kw):  # noqa: F811
    scenario, graph_id = an_attack_subject(session, min_nodes=4)
    subject = session.subject(scenario, graph_id)
    n_a = 2  # any split: the first two alerts play A
    rngs = [np.random.default_rng(s) for s in seeds]
    return scenario, graph_id, subject, random_walks(
        session, subject, n_a, rngs, exclude_row=session.corpus_row(scenario, graph_id), **kw)


def test_random_walks_are_legal_paths_that_end_where_they_say(session, monkeypatch):  # noqa: F811
    # A fringe nothing can pass, so every walk runs to its budget.
    monkeypatch.setattr(session.neighbourhoods, "tol", 1e12)
    scenario, graph_id, subject, walks = walks_of(session, range(5), max_frac=1.0, min_nodes=1)
    tau = session.neighbourhoods.regions[subject.label].tau
    for walk in walks:
        assert walk["stop"] == "min_nodes"
        assert walk["n_deleted"] == subject.encoded.n_nodes - 1
        assert walk["origins"] == "".join("A" if n < 2 else "B" for n in walk["deleted"])
        state = session.explain(scenario, graph_id, walk["deleted"], with_graph=False)
        assert state["n_nodes"] == 1
        assert state["current"]["neighbourhood"]["own"]["score"] == pytest.approx(
            walk["final_ratio"] * tau, abs=1e-4)
    assert len({tuple(w["deleted"]) for w in walks}) > 1  # not one path five times


def test_random_walks_stop_where_the_greedy_walk_would(session):  # noqa: F811
    scenario, graph_id, subject, walks = walks_of(session, range(5), max_frac=0.5, min_nodes=2)
    greedy = greedy_walk(session, subject, max_frac=0.5, min_nodes=2,
                         exclude_row=session.corpus_row(scenario, graph_id))
    tol = session.neighbourhoods.tol
    for walk in walks:
        assert walk["n_deleted"] <= int(0.5 * subject.encoded.n_nodes)
        if walk["stop"] == "exit_fringe":
            assert walk["final_ratio"] > 1.0 + tol
            assert walk["exit_fringe_step"] == walk["n_deleted"]
        if walk["n_deleted"] == 0:  # out before any deletion, like the greedy walk
            assert walk["stop"] == greedy["stop"] == "exit_fringe"


def test_random_walks_follow_their_seeds(session):  # noqa: F811
    paths = [[w["deleted"] for w in walks_of(session, [3, 4], max_frac=1.0, min_nodes=1)[3]]
             for _ in range(2)]
    assert paths[0] == paths[1]


def test_no_benign_graph_of_that_size_is_an_error(session):  # noqa: F811
    with pytest.raises(ValueError, match="exactly 999 alerts"):
        planted_search(session, benign_nodes=999)


def test_the_summary_counts_add_up():
    def walk(label, a, b, fringe, ideal):
        steps = [{"origin": "A"}] * a + [{"origin": "B"}] * b
        return {"label": label, "kept": True, "a": {"scenario": "", "graph_id": 0},
                "n_a": 4, "n_b": 1, "n_deleted": a + b, "n_from_a": a, "n_from_b": b,
                "n_from_a_radius": a, "n_from_b_radius": b, "exit_radius_step": a + b,
                "exit_fringe_step": fringe, "first_origin": steps[0]["origin"],
                "chance": 0.5, "ideal": ideal, "stop": "exit_fringe", "steps": steps}

    discarded = {"label": "x", "kept": False, "a": {"scenario": "", "graph_id": 1}, "n_a": 2}
    summary = summarise([walk("x", 3, 0, 3, True), walk("x", 1, 1, None, False), discarded])
    x = summary["classes"]["x"]
    assert (x["n_merged"], x["n_discarded"], x["n_walks"]) == (3, 1, 2)
    assert x["discard_rate"] == pytest.approx(1 / 3)
    assert (x["deleted_a"], x["deleted_b"]) == (4, 1)
    assert x["share_a"] == pytest.approx(0.8)
    assert x["mean_share_a"] == pytest.approx((1.0 + 0.5) / 2)
    assert (x["first_from_a"], x["only_a"], x["ideal"], x["exit_fringe"]) == (2, 1, 1, 1)
    assert x["n_a_graphs"] == 2
    assert x["mean_share_b"] == pytest.approx(0.5)
    assert (x["b_emptied"], x["b_emptied_first"]) == (1, 0)  # its B came after an A
    assert x["random"] is None  # walks without random runs


def test_random_runs_are_scored_apart_then_averaged():
    def run(origins, fringe):
        return {"origins": origins, "n_deleted": len(origins), "n_from_a": origins.count("A"),
                "n_from_b": origins.count("B"), "exit_radius_step": fringe,
                "exit_fringe_step": fringe}

    walks = [{"n_b": 2, "random": [run("BBA", 3), run("AA", None)]},
             {"n_b": 2, "random": [run("AB", None), run("AAAA", 4)]}]
    r = summarise_random(walks)
    assert r["n_runs"] == 2
    # Run 1: 2 of 5 deletions from A; run 2: all 6.
    assert r["share_a"]["runs"] == pytest.approx([0.4, 1.0])
    assert r["share_a"]["mean"] == pytest.approx(0.7)
    assert r["share_a"]["std"] == pytest.approx(0.3)
    assert r["mean_share_b"]["runs"] == pytest.approx([(1 + 0.5) / 2, 0.0])
    assert r["b_emptied"]["runs"] == pytest.approx([0.5, 0.0])
    assert r["b_emptied_first"]["runs"] == pytest.approx([0.5, 0.0])
    assert r["exit_fringe"]["runs"] == pytest.approx([0.5, 0.5])
