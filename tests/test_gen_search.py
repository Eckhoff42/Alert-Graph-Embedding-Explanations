"""The greedy explanation search, against a real tiny run."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.search import greedy_walk, search, summarise_walks  # noqa: E402
from tests.test_gen_explain import an_attack_subject, gen_run, session  # noqa: E402,F401


def walk_of(session, **kw):  # noqa: F811 - the fixture, passed through
    scenario, graph_id = an_attack_subject(session, min_nodes=4)
    subject = session.subject(scenario, graph_id)
    return scenario, graph_id, greedy_walk(
        session, subject, exclude_row=session.corpus_row(scenario, graph_id), **kw)


def own_score(look: dict) -> float:
    return look["neighbourhood"]["own"]["score"]


def as_score(session, label: str, ratio: float) -> float:  # noqa: F811
    """A walk records ratios; compare scores, since the tiny test classes are
    identical graphs whose radius is float noise, and so is any ratio to it."""
    return ratio * session.neighbourhoods.regions[label].tau


def test_every_step_takes_the_deletion_that_pushes_furthest_out(session, monkeypatch):  # noqa: F811
    # A fringe nothing can pass, so the walk runs to its budget: the tiny test
    # regions are so narrow that a walk would otherwise often stop at step 0.
    monkeypatch.setattr(session.neighbourhoods, "tol", 1e12)
    scenario, graph_id, walk = walk_of(session, max_frac=1.0, min_nodes=1)
    assert walk["steps"]
    for i, step in enumerate(walk["steps"]):
        state = session.explain(scenario, graph_id, walk["deleted"][:i], with_graph=False)
        scores = {c["node"]: own_score(c) for c in state["candidates"]}
        # Embedded in a different batch than the walk's own pass, so the last
        # bits may move; the pick must still be the best up to that noise.
        assert scores[step["node"]] >= max(scores.values()) - 1e-4
        assert as_score(session, walk["label"], step["ratio"]) == pytest.approx(
            scores[step["node"]], abs=1e-4)


def test_a_walk_stays_inside_its_budget(session):  # noqa: F811
    for max_frac, min_nodes in [(0.5, 2), (1.0, 3), (0.25, 1)]:
        _, _, walk = walk_of(session, max_frac=max_frac, min_nodes=min_nodes)
        assert walk["n_deleted"] <= math.floor(max_frac * walk["n_nodes"])
        assert len(walk["remaining"]) >= min_nodes
        if walk["stop"] in ("max_frac", "min_nodes"):
            assert walk["exit_fringe_step"] is None


def test_a_walk_is_a_path_the_explorer_accepts(session):  # noqa: F811
    scenario, graph_id, walk = walk_of(session, max_frac=1.0, min_nodes=1)
    state = session.explain(scenario, graph_id, walk["deleted"], with_graph=False)
    assert state["n_nodes"] == len(walk["remaining"])
    assert own_score(state["current"]) == pytest.approx(
        as_score(session, walk["label"], walk["final_ratio"]), abs=1e-4)


def test_the_exits_are_recorded_in_order(session):  # noqa: F811
    _, _, walk = walk_of(session, max_frac=1.0, min_nodes=1)
    tol = session.neighbourhoods.tol
    ratios = [walk["start_ratio"], *(s["ratio"] for s in walk["steps"])]
    first_out = next((i for i, r in enumerate(ratios) if r > 1.0), None)
    assert walk["exit_radius_step"] == first_out
    if walk["stop"] == "exit_fringe":
        assert ratios[-1] > 1.0 + tol
        assert walk["exit_fringe_step"] == walk["n_deleted"]
        assert walk["exit_radius_step"] <= walk["exit_fringe_step"]


def test_search_writes_strict_json(session):  # noqa: F811
    result = search(session, max_frac=1.0, min_nodes=1)
    json.dumps(result, allow_nan=False)
    assert result["config"]["method"] == "knn"
    for walk in result["walks"]:
        assert walk["stored_ratio"] <= 1.0
        assert walk["label"] != "benign"
    assert result["summary"]["all"]["n"] == len(result["walks"])


def test_the_summary_counts_add_up():
    def walk(label, radius, fringe, stop, names):
        return {"label": label, "exit_radius_step": radius, "exit_fringe_step": fringe,
                "stop": stop, "n_nodes": 10, "destination": [],
                "steps": [{"name": n} for n in names]}

    summary = summarise_walks([
        walk("a", 1, 2, "exit_fringe", ["x", "y"]),
        walk("a", 1, None, "max_frac", ["x"]),
        walk("b", None, None, "min_nodes", ["z"]),
    ])
    a = summary["classes"]["a"]
    assert (a["n"], a["exit_radius"], a["exit_fringe"]) == (2, 2, 1)
    assert a["stops"]["max_frac"] == 1
    assert a["top_first"] == [{"name": "x", "count": 2}]
    assert a["median_frac_fringe"] == pytest.approx(0.2)
    assert summary["all"]["destinations"] == {"none": 1}
    assert np.isclose(summary["all"]["median_steps_radius"], 1.0)
