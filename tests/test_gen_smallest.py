"""The smallest changes to the knowledge base, against a real tiny run."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.explain import apply_deletions  # noqa: E402
from alertgraph.gen.smallest import smallest_changes  # noqa: E402
from tests.test_gen_explain import gen_run, session  # noqa: E402,F401


def test_every_deletion_is_ranked_smallest_first(session):  # noqa: F811
    result = smallest_changes(session, top=7, batch_size=16)
    json.dumps(result, allow_nan=False)
    corpus = session.corpus
    summary = result["summary"]
    attacks = corpus.labels != "benign"
    assert summary["n_graphs"] == int(attacks.sum())
    # A graph of n alerts allows exactly n deletions of one alert each.
    multi = attacks & (corpus.n_nodes > 1)
    assert summary["n_changes"] == int(corpus.n_nodes[multi].sum())
    assert "benign" not in summary["classes"]
    assert sum(c["n"] for c in summary["classes"].values()) == summary["n_changes"]

    rows = result["changes"]
    assert [r["rank"] for r in rows] == list(range(1, 8))
    distances = [r["distance"] for r in rows]
    assert distances == sorted(distances)
    assert distances[0] == pytest.approx(summary["distance"]["q00"])
    assert len({(r["scenario"], r["graph_id"], r["node"]) for r in rows}) == len(rows)
    assert all(r["graph_label"] != "benign" for r in rows)
    assert sum(c["n_top"] for c in summary["classes"].values()) == len(rows)


def test_a_row_is_the_distance_its_deletion_moves_the_graph(session):  # noqa: F811
    row = smallest_changes(session, top=1)["changes"][0]
    subject = session.subject(row["scenario"], row["graph_id"])
    assert row["graph_label"] == subject.label
    assert row["alert_label"] == subject.nodes[row["node"]]["label"]
    out = session.embed([subject.encoded, apply_deletions(subject.encoded, [row["node"]])])
    assert np.linalg.norm(out[1].astype(np.float64) - out[0]) == pytest.approx(
        row["distance"], rel=1e-4, abs=1e-6)


def test_batching_moves_only_the_last_bits(session):  # noqa: F811
    # The tiny run's graphs are near-copies, so which of the tied rows comes
    # first is float32 noise; the distances themselves must agree.
    small = smallest_changes(session, top=5, batch_size=2)
    large = smallest_changes(session, top=5, batch_size=4096)
    np.testing.assert_allclose([r["distance"] for r in small["changes"]],
                               [r["distance"] for r in large["changes"]], rtol=1e-4)
    assert small["summary"]["n_changes"] == large["summary"]["n_changes"]


def test_the_silhouette_curve_replays_every_change_in_order(session):  # noqa: F811
    from sklearn.metrics import silhouette_score

    result = smallest_changes(session, top=3, batch_size=8, seed=4, n_random=3)
    summary, curves = result["summary"], result["silhouette"]
    corpus = session.corpus
    attacks = corpus.labels != "benign"
    start = silhouette_score(corpus.embeddings[attacks], corpus.labels[attacks])
    randoms = curves["random_orders"]
    assert [c["seed"] for c in randoms] == [4, 5, 6]
    for c in [curves["smallest_first"], *randoms]:
        assert c["steps"] == curves["smallest_first"]["steps"]
        assert c["n_changes"] == summary["n_changes"]
        assert c["n_applied"] + c["n_skipped"] == c["n_changes"]
        # Each graph of n alerts keeps one: its last change is the one skipped.
        assert c["n_skipped"] == summary["n_graphs_changed"]
        assert c["steps"][0] == 0 and c["steps"][-1] == c["n_changes"]
        assert c["steps"][:4] == [0, 1, 2, 3]
        assert c["steps"] == sorted(set(c["steps"]))
        assert len(c["steps"]) == len(c["silhouette"])
        assert c["start"] == pytest.approx(start, abs=1e-4)
        assert c["start"] == curves["smallest_first"]["start"]


def test_each_curve_point_is_the_silhouette_with_those_changes_applied(session):  # noqa: F811
    """Not a sum of single-deletion deltas: at step k, every graph carries all of
    its first-k deletions at once, is re-embedded in that state, and the curve is
    the silhouette of those embeddings. Rebuilt here from scratch at every step."""
    from sklearn.metrics import silhouette_score

    from alertgraph.gen.explain import Subject, enumerate_edits
    from alertgraph.gen.smallest import silhouette_curve
    from alertgraph.io import load_payload

    corpus = session.corpus
    graphs = []
    for row in np.flatnonzero(corpus.labels != "benign").tolist():
        scenario = str(corpus.scenarios[row])
        gid = int(corpus.graph_ids[row])
        payload = load_payload(session._scenario_path(scenario))
        encoded = Subject.from_nx(scenario, gid, payload["graphs"][gid]).encoded
        graphs.append((row, str(corpus.labels[row]), encoded,
                       session.embed([encoded]).astype(np.float64)[0]))
    # Every legal deletion of every graph, a graph's own deletions back to back,
    # so most steps land on a graph an earlier step already changed.
    owners, nodes = [], []
    for g, (_, _, encoded, _) in enumerate(graphs):
        for edit in enumerate_edits(encoded):
            owners.append(g)
            nodes.append(edit.node)
    owners, nodes = np.asarray(owners), np.asarray(nodes)
    assert len(owners) > len(set(owners.tolist()))

    min_nodes = 1
    curve = silhouette_curve(session, graphs, owners, nodes, min_nodes=min_nodes,
                             batch_size=3, marks=len(owners))
    assert curve["steps"] == list(range(len(owners) + 1))

    labels = [g[1] for g in graphs]
    deleted: list[list[int]] = [[] for _ in graphs]
    for k in range(len(owners) + 1):
        if k:
            g, node = int(owners[k - 1]), int(nodes[k - 1])
            if graphs[g][2].n_nodes - len(deleted[g]) - 1 >= min_nodes:
                deleted[g].append(node)
        states = [apply_deletions(encoded, d) for (_, _, encoded, _), d in zip(graphs, deleted)]
        z = session.embed(states).astype(np.float64)
        assert curve["silhouette"][k] == pytest.approx(silhouette_score(z, labels), abs=1e-4)
