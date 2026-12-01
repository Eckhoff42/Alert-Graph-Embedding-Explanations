"""Perturbation explanations: graph surgery, the session, and the worker protocol.

The surgery half is pure numpy and runs without the `gen` extra. Everything
that embeds anything is guarded on torch, and the one test that reads a real
training run is marked `slow`.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from alertgraph.gen.data import EncodedGraph
from alertgraph.gen.explain import (
    BadRequest,
    EmptyGraph,
    UnsupportedKind,
    apply_deletions,
    bridge_attr,
    enumerate_edits,
    leaf_nodes,
    n_pieces,
    out_degree,
    splits_graph,
    surviving_ids,
    undirected_degree,
)

from tests.gen_helpers import EDGE_DIM, NODE_DIM

ROOT = Path(__file__).resolve().parents[1]


def graph_from(edges: list[tuple[int, int]], n_nodes: int, *, seed: int = 0) -> EncodedGraph:
    """An `EncodedGraph` with the given shape and arbitrary but distinct features.

    Node row `i` is filled with `i`, so a deletion that keeps the wrong rows is
    visible rather than merely wrong by a float.
    """
    rng = np.random.default_rng(seed)
    x = np.tile(np.arange(n_nodes, dtype=np.float32)[:, None], (1, NODE_DIM))
    src = np.asarray([u for u, _ in edges], dtype=np.int64)
    dst = np.asarray([v for _, v in edges], dtype=np.int64)
    return EncodedGraph(
        x=x,
        edge_attr=rng.normal(0, 1, (len(edges), EDGE_DIM)).astype(np.float32),
        src=src, dst=dst, y="dirb", graph_id=7, scenario="testing",
    )


def path_graph(n: int, **kw) -> EncodedGraph:
    return graph_from([(i, i + 1) for i in range(n - 1)], n, **kw)


# --------------------------------------------------------------------------
# degrees and leaves


@pytest.mark.parametrize("n", [2, 3, 5, 9])
def test_undirected_degree_matches_networkx_on_a_chain(n):
    graph = path_graph(n)
    expected = nx.Graph()
    expected.add_nodes_from(range(n))
    expected.add_edges_from(zip(graph.src.tolist(), graph.dst.tolist()))
    assert undirected_degree(graph).tolist() == [expected.degree(i) for i in range(n)]


def test_leaf_is_the_last_alert_on_a_timeline():
    #  0 -> 1 -> 2 -> 4
    #       |     `-> 3
    #       `-> 5
    graph = graph_from([(0, 1), (1, 2), (2, 4), (2, 3), (1, 5)], 6)
    assert out_degree(graph).tolist() == [1, 2, 2, 0, 0, 0]
    assert leaf_nodes(graph).tolist() == [3, 4, 5]


def test_leaf_agrees_with_the_stats_notion_of_a_leaf():
    """The two uses of the word are the same set, and must stay that way.

    `alertgraph.stats` has counted `n_leaves` as out-degree 0 since before this
    module existed. Using the word for anything else here -- undirected degree
    1, say -- would give two different meanings in one codebase, which is the
    reason this rule is the one it is.
    """
    for graph in (path_graph(4), graph_from([(0, 1), (1, 2), (0, 2)], 3)):
        stats_leaves = [
            i for i in range(graph.n_nodes) if i not in set(graph.src.tolist())
        ]
        assert leaf_nodes(graph).tolist() == stats_leaves


def test_any_node_can_be_taken_all_the_way_down():
    """Why a walk never gets stuck: every alive alert is a candidate.

    A triangle has no undirected degree-1 node and only one leaf; under the
    rewiring rule all three alerts are on offer, and taking interior alerts
    first still runs to a single node.
    """
    triangle = graph_from([(0, 1), (1, 2), (0, 2)], 3)
    assert [edit.node for edit in enumerate_edits(triangle)] == [0, 1, 2]

    graph = graph_from([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)], 4)
    taken = []
    while len(taken) < graph.n_nodes - 1:
        edits = enumerate_edits(graph, taken)
        assert len(edits) == graph.n_nodes - len(taken)
        taken.append(edits[len(edits) // 2].node)     # from the middle
    assert enumerate_edits(graph, taken) == []


def test_splits_graph_spots_a_cut_vertex():
    #  0 -> 1 -> 2, and 3 -> 2: alert 2 is the only thing holding 3 on, and as
    #  a leaf it has no child to bridge its parents to.
    graph = graph_from([(0, 1), (1, 2), (3, 2)], 4)
    assert splits_graph(graph, 2) is True
    # A root fork: 0 -> 1 and 0 -> 2, nothing else joining 1 and 2.
    assert splits_graph(graph_from([(0, 1), (0, 2)], 3), 0) is True
    # Chain ends never split, and neither does the middle -- it is bridged.
    for node in range(4):
        assert splits_graph(path_graph(4), node) is False


def test_splits_graph_counts_only_new_pieces():
    # Already two pieces; deleting the end of one does not add a third.
    graph = graph_from([(0, 1), (1, 2), (3, 4)], 5)
    assert n_pieces(graph) == 2
    assert splits_graph(graph, 2) is False
    assert splits_graph(graph, 1) is False


# --------------------------------------------------------------------------
# deletion


def test_apply_deletions_keeps_the_right_rows_and_reindexes():
    graph = path_graph(5)
    out = apply_deletions(graph, [0])
    assert out.n_nodes == 4
    # Row values are the original ids, so this asserts identity, not just shape.
    assert out.x[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert out.src.tolist() == [0, 1, 2]
    assert out.dst.tolist() == [1, 2, 3]
    assert surviving_ids(graph.n_nodes, [0]).tolist() == [1, 2, 3, 4]


def test_apply_deletions_drops_only_incident_edges():
    graph = graph_from([(0, 1), (1, 2), (2, 4), (2, 3), (1, 5)], 6)
    out = apply_deletions(graph, [5])                 # a leaf hanging off node 1
    assert out.n_nodes == 5 and out.n_edges == 4
    assert out.x[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert list(zip(out.src.tolist(), out.dst.tolist())) == [(0, 1), (1, 2), (2, 4), (2, 3)]


def test_apply_deletions_preserves_the_low_to_high_invariant():
    graph = graph_from([(0, 1), (1, 2), (2, 4), (2, 3), (1, 5)], 6)
    out = apply_deletions(graph, [0, 5])
    assert out.n_nodes == 4
    assert (out.src < out.dst).all(), "every edge must still run low -> high"
    assert out.src.max() < out.n_nodes and out.dst.max() < out.n_nodes


def test_apply_deletions_is_order_free_and_composable():
    graph = path_graph(6)
    for deleted in ([0, 5], [2, 3]):
        both = apply_deletions(graph, deleted)
        for other in (apply_deletions(graph, deleted[::-1]),
                      apply_deletions(apply_deletions(graph, deleted[1:]), [deleted[0]])):
            assert np.array_equal(both.x, other.x)
            assert np.array_equal(both.src, other.src)
            assert np.array_equal(both.dst, other.dst)
            assert np.allclose(both.edge_attr, other.edge_attr)


def real_edge(types: tuple[str, ...], dt: float, n_shared: int) -> np.ndarray:
    from alertgraph.features import encode_edge

    return encode_edge({"matched_types": types, "dt": dt, "n_shared_values": n_shared})


def test_deleting_an_interior_node_bridges_its_parents_to_its_children():
    #  0 -> 2 -> 3, 1 -> 2 -> 4: deleting 2 links both parents to both children.
    from alertgraph.config import PROPERTY_TYPES

    first, second = PROPERTY_TYPES[0], PROPERTY_TYPES[1]
    graph = graph_from([(0, 2), (1, 2), (2, 3), (2, 4)], 5)
    graph.edge_attr = np.stack([
        real_edge((first,), 2.0, 3), real_edge((first,), 1.0, 1),
        real_edge((second,), 5.0, 2), real_edge((first,), 4.0, 1),
    ])
    out = apply_deletions(graph, [2])
    assert out.x[:, 0].tolist() == [0.0, 1.0, 3.0, 4.0]
    assert list(zip(out.src.tolist(), out.dst.tolist())) == [(0, 2), (0, 3), (1, 2), (1, 3)]
    assert (out.src < out.dst).all()
    # 0 -> 3 stood for 0 -> 2 -> 3: types unioned, dt summed, shared count the min.
    assert np.allclose(out.edge_attr[0], real_edge((first, second), 7.0, 2))
    assert np.allclose(out.edge_attr[0], bridge_attr(graph.edge_attr[0], graph.edge_attr[2]))


def test_a_bridge_never_displaces_an_existing_edge():
    graph = graph_from([(0, 1), (1, 2), (0, 2)], 3)
    out = apply_deletions(graph, [1])
    assert list(zip(out.src.tolist(), out.dst.tolist())) == [(0, 1)]
    assert np.array_equal(out.edge_attr[0], graph.edge_attr[2])


def test_bridges_chain_through_consecutive_deletions():
    graph = path_graph(5)
    out = apply_deletions(graph, [1, 2, 3])
    assert out.n_nodes == 2
    assert list(zip(out.src.tolist(), out.dst.tolist())) == [(0, 1)]


def test_apply_deletions_refuses_a_bad_or_total_deletion():
    graph = path_graph(3)
    with pytest.raises(BadRequest):
        apply_deletions(graph, [9])
    with pytest.raises(BadRequest):
        apply_deletions(graph, [-1])
    with pytest.raises(EmptyGraph):
        apply_deletions(graph, [0, 1, 2])


def test_apply_deletions_matches_an_nx_subgraph():
    """The equivalence the whole module rests on.

    Deleting rows from an `EncodedGraph` has to give exactly what re-encoding
    the relabelled `nx` subgraph would give -- otherwise a perturbed graph is
    not the graph the builder would have emitted, and its embedding means
    nothing.
    """
    from alertgraph.features import NodeFeatureSchema, vectorise_graphs
    from alertgraph.gen.data import encode_graph

    from tests.synthetic import build, chain, to_alerts

    records = chain(9, srcip="10.0.0.9")
    alerts = to_alerts(records)
    built, _ = build(records, max_size=100)
    vectorise_graphs(built, alerts, NodeFeatureSchema().fit(alerts))
    graph = built[0]
    encoded = encode_graph(graph)

    # A leaf has no children, so deleting one adds no bridge and must be
    # exactly the subgraph.
    for victim in leaf_nodes(encoded).tolist():
        rest = sorted(set(graph.nodes) - {victim})
        relabelled = nx.relabel_nodes(
            graph.subgraph(rest), {old: new for new, old in enumerate(rest)}, copy=True)
        expected = encode_graph(relabelled)
        got = apply_deletions(encoded, [victim])
        assert np.array_equal(got.x, expected.x)
        assert np.array_equal(got.edge_attr, expected.edge_attr)
        assert np.array_equal(got.src, expected.src)
        assert np.array_equal(got.dst, expected.dst)


# --------------------------------------------------------------------------
# the edit registry


def test_enumerate_edits_addresses_original_ids():
    graph = path_graph(5)
    assert [edit.node for edit in enumerate_edits(graph)] == [0, 1, 2, 3, 4]
    # Named in the ORIGINAL numbering, which is what makes a breadcrumb stable.
    assert [edit.node for edit in enumerate_edits(graph, [2])] == [0, 1, 3, 4]
    assert [edit.node for edit in enumerate_edits(graph, [2, 0])] == [1, 3, 4]


def test_enumerate_edits_stops_at_one_node():
    assert enumerate_edits(path_graph(3), [2, 1]) == []


def test_enumerate_edits_rejects_an_unknown_kind():
    with pytest.raises(UnsupportedKind):
        enumerate_edits(path_graph(3), kinds=["delete_universe"])



# --------------------------------------------------------------------------
# the session and the worker -- need the optional extras

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.config import DataConfig, GenConfig, ModelConfig, TrainConfig  # noqa: E402
from alertgraph.gen.explain import ExplainSession, describe, handle, serve  # noqa: E402
from alertgraph.gen.runner import run as run_gen  # noqa: E402


@pytest.fixture(scope="module")
def gen_run(tmp_path_factory):
    """A real, tiny training run to explain graphs against.

    Built rather than stubbed: what this module has to get right is that a
    perturbed graph travels the same encode -> standardise -> embed path as the
    corpus it is measured against, and a fake model would not test that at all.
    Chains of five alerts give every attack graph two leaves and room for a
    walk.
    """
    import json as _json

    from alertgraph.config import AlertGraphConfig, FeatureConfig
    from alertgraph.io import save_graphs
    from alertgraph.pipeline import run as build_run

    from tests.synthetic import wazuh

    records, stream = [], 0
    plan = [("benign", 60), ("dirb", 12), ("dnsteal", 10)]
    for label, n_graphs in plan:
        for _ in range(n_graphs):
            stream += 1
            # One address pair per stream, so every alert links only to the one
            # before it and the component comes out a chain -- which is what
            # the real corpus overwhelmingly is, and the only shape that has
            # leaves to delete. Sharing an agent across streams would fuse them
            # into one blob with no degree-1 node anywhere in it.
            for i in range(5):
                records.append(wazuh(
                    1_000_000.0 + stream * 1000 + i, label=label,
                    srcip=f"10.{stream // 250}.{stream % 250}.1",
                    agent_ip=f"10.9.{stream // 250}.{stream % 250}",
                    description=f"{label} rule", groups=(label,),
                    uid=f"{label}-{stream}-{i}",
                ))

    build_dir = tmp_path_factory.mktemp("build")
    source = build_dir / "alerts.json"
    source.write_text("\n".join(_json.dumps(r) for r in records))
    result = build_run(source, presets=("minimal",),
                       config=AlertGraphConfig(time_cutoff=30.0),
                       feature_config=FeatureConfig())
    graphs = result.presets["minimal"].graphs
    save_graphs(graphs, build_dir / "graphs_minimal.pkl", preset="minimal",
                node_feature_dim=len(graphs[0].nodes[0]["x"]),
                node_schema_fingerprint="test", compress=False)

    config = GenConfig(
        data=DataConfig(max_benign=60),
        model=ModelConfig(graph_rep_dim=32, n_prop_layers=2),
        training=TrainConfig(n_steps=40, batch_size=8, eval_every=20,
                             n_val_pairs=60, n_test_pairs=80, n_threads=2),
    )
    run = run_gen(build_dir, config, out_root=tmp_path_factory.mktemp("gen"),
                  name="explain-unit", make_plots=False)
    return run.run_dir


@pytest.fixture(scope="module")
def session(gen_run):
    made = ExplainSession(gen_run)
    yield made
    made.close()


def a_subject(session, min_nodes: int = 4) -> tuple[str, int]:
    """Some graph in the corpus big enough to walk. Scenario is "" here."""
    corpus = session.corpus
    order = np.argsort(-corpus.n_nodes)
    for row in order.tolist():
        if corpus.n_nodes[row] >= min_nodes:
            return str(corpus.scenarios[row]), int(corpus.graph_ids[row])
    raise AssertionError("no graph large enough in the test corpus")


def test_session_describes_itself(session):
    told = describe(session)
    assert told["space"] == "trained"
    assert told["kinds"] == ["delete_leaf", "delete_node"]
    assert told["corpus"]["n"] == len(session.corpus.labels)
    assert set(told["classes"]) <= set(told["corpus"]["class_counts"])


def test_embedding_a_lone_node_does_not_raise(session):
    """The regression for the crash that padding exists to avoid.

    The vendored GMN runs its edge MLP unconditionally, so a batch whose graphs
    are all edgeless multiplies a (0, edge_dim) matrix and raises. Deleting a
    leaf from a two-node graph produces exactly that, and two nodes is the
    median graph in this corpus -- so this is an ordinary request, not an edge
    case.
    """
    lone = EncodedGraph(
        x=np.zeros((1, session.node_dim), np.float32),
        edge_attr=np.zeros((0, session.edge_dim), np.float32),
        src=np.zeros(0, np.int64), dst=np.zeros(0, np.int64), y="benign",
    )
    alone = session.embed([lone])
    assert alone.shape == (1, session.corpus.embeddings.shape[1])
    assert np.isfinite(alone).all()

    # And the pad must not move the rows it shares a batch with.
    pair = EncodedGraph(
        x=np.zeros((2, session.node_dim), np.float32),
        edge_attr=np.zeros((1, session.edge_dim), np.float32),
        src=np.zeros(1, np.int64), dst=np.ones(1, np.int64), y="benign",
    )
    together = session.embed([lone, pair])
    assert np.abs(together[0] - alone[0]).max() < 1e-6


def test_explain_reports_a_walk_and_its_candidates(session):
    scenario, graph_id = a_subject(session)
    state = session.explain(scenario, graph_id)
    assert state["deleted"] == []
    assert state["n_nodes"] == state["original_n_nodes"]
    assert not state["terminal"]
    # Every alert is a candidate.
    assert [c["node"] for c in state["candidates"]] == list(range(state["n_nodes"]))
    assert state["graph"]["bridges"] == []
    for candidate in state["candidates"]:
        assert candidate["kind"] == "delete_node"
        assert candidate["n_nodes"] == state["n_nodes"] - 1
        assert set(candidate["class_distance"]) == set(state["classes"])


def test_explain_is_a_pure_function_of_the_path(session):
    scenario, graph_id = a_subject(session)
    first = session.explain(scenario, graph_id)
    step = first["candidates"][0]["node"]
    walked = session.explain(scenario, graph_id, [step])
    again = session.explain(scenario, graph_id, [step])
    assert walked["current"]["nn_distance"] == again["current"]["nn_distance"]
    assert walked["deleted"] == [step]
    assert walked["n_nodes"] == first["n_nodes"] - 1


def test_candidate_deltas_agree_with_the_states_they_compare(session):
    scenario, graph_id = a_subject(session)
    state = session.explain(scenario, graph_id)
    parent = state["current"]
    for candidate in state["candidates"]:
        assert candidate["delta"]["nn_distance"] == pytest.approx(
            candidate["nn_distance"] - parent["nn_distance"])
        assert candidate["delta"]["own_class_distance"] == pytest.approx(
            candidate["own_class_distance"] - parent["own_class_distance"])
        assert candidate["delta"]["flipped"] == (
            candidate["predicted"] != parent["predicted"])
        assert candidate["delta"]["moved"] >= 0.0


def an_attack_subject(session, min_nodes: int = 3) -> tuple[str, int]:
    """Like `a_subject`, but one whose class has a neighbourhood to leave."""
    corpus = session.corpus
    for row in np.argsort(-corpus.n_nodes).tolist():
        if corpus.n_nodes[row] >= min_nodes and corpus.labels[row] != "benign":
            return str(corpus.scenarios[row]), int(corpus.graph_ids[row])
    raise AssertionError("no attack graph large enough in the test corpus")


def test_every_state_is_scored_against_the_neighbourhoods(session):
    scenario, graph_id = an_attack_subject(session)
    state = session.explain(scenario, graph_id)
    for look in [state["current"], *state["candidates"]]:
        verdict = look["neighbourhood"]
        assert set(verdict["ratio"]) == set(session.neighbourhoods.classes)
        own = verdict["own"]
        assert own["zone"] in ("inside", "fringe", "outside")
        assert 0.0 < own["p"] <= 1.0


def test_neighbourhood_deltas_agree_with_the_zones_they_compare(session):
    scenario, graph_id = an_attack_subject(session)
    state = session.explain(scenario, graph_id)
    before = state["current"]["neighbourhood"]["own"]
    for candidate in state["candidates"]:
        delta = candidate["delta"]["neighbourhood"]
        after = candidate["neighbourhood"]["own"]
        assert delta["zone"] == [before["zone"], after["zone"]]
        assert delta["exits"] == (before["zone"] != "outside" and after["zone"] == "outside")
        assert delta["enters"] == (before["zone"] == "outside" and after["zone"] != "outside")
        if before["ratio"] is not None and after["ratio"] is not None:
            assert delta["ratio"] == pytest.approx(after["ratio"] - before["ratio"])


def test_a_corpus_subject_is_not_scored_against_itself(session):
    """At zero deletions a training graph is its own nearest member; the
    neighbourhood test must not count that."""
    scenario, graph_id = an_attack_subject(session)
    row = session.corpus_row(scenario, graph_id)
    assert row is not None
    state = session.explain(scenario, graph_id)
    label = state["label"]
    embedding = session.corpus.embeddings[row][None]
    kept = session.neighbourhoods.raw(embedding)[0]
    left_out = session.neighbourhoods.raw(embedding, row)[0]
    at = session.neighbourhoods.classes.index(label)
    assert state["current"]["neighbourhood"]["own"]["score"] == pytest.approx(
        left_out[at], rel=1e-4, abs=1e-5)
    assert left_out[at] >= kept[at]


def test_the_neighbourhoods_op_returns_drawable_shapes(session):
    shapes = handle(session, {"op": "neighbourhoods"})
    assert shapes["q"] == session.neighbourhoods.q
    for name, region in shapes["classes"].items():
        assert (session.corpus.labels[region["rows"]] == name).all()
        assert region["tau"] >= 0
    # And the handshake names the parameters without the member rows.
    told = describe(session)["neighbourhoods"]
    assert set(told["classes"]) == set(shapes["classes"])
    assert all("rows" not in region for region in told["classes"].values())


def test_the_assess_op_scores_vectors_it_is_handed(session):
    rows = np.flatnonzero(session.corpus.labels != "benign")[:3]
    vectors = session.corpus.embeddings[rows]
    label = str(session.corpus.labels[rows[0]])
    told = handle(session, {"op": "assess", "label": label,
                            "embeddings": vectors.tolist()})
    assert told["neighbourhood"] == session.neighbourhoods.assess(vectors, label)
    with pytest.raises(BadRequest):
        handle(session, {"op": "assess", "label": label, "embeddings": [[1.0, 2.0]]})


def test_the_membership_op_scores_the_held_out_split(session):
    told = handle(session, {"op": "membership"})
    with np.load(session.run_dir / "embeddings.npz") as data:
        labels = data["labels"]
    assert sum(c["n"] for c in told["classes"].values()) == len(labels)
    assert len(told["graphs"]) == int((labels != "benign").sum())
    # Scored once per worker.
    assert handle(session, {"op": "membership"}) is told


def test_walking_to_the_end_terminates_cleanly(session):
    scenario, graph_id = a_subject(session)
    deleted: list[int] = []
    state = session.explain(scenario, graph_id)
    while not state["terminal"]:
        deleted.append(state["candidates"][0]["node"])
        state = session.explain(scenario, graph_id, deleted)
    assert state["n_nodes"] == 1
    assert state["n_edges"] == 0
    assert state["below_min_size"] is True
    assert state["candidates"] == []
    # Exactly n-1 steps, always: every alert is deletable at every step.
    assert len(deleted) == state["original_n_nodes"] - 1
    # The last state is still a real answer, not a hole.
    assert np.isfinite(state["current"]["nn_distance"])


def test_explain_bridges_around_an_interior_step(session):
    scenario, graph_id = a_subject(session, min_nodes=5)
    edges = session.subject(scenario, graph_id).edges
    interior = 2
    parents = {e["src"] for e in edges if e["dst"] == interior}
    children = {e["dst"] for e in edges if e["src"] == interior}
    linked = {(e["src"], e["dst"]) for e in edges}
    expected = sorted((a, c) for a in parents for c in children if (a, c) not in linked)

    state = session.explain(scenario, graph_id, [interior])
    assert state["deleted"] == [interior]
    assert sorted((b["src"], b["dst"]) for b in state["graph"]["bridges"]) == expected
    assert state["n_edges"] == len(linked) - len(parents) - len(children) + len(expected)


def test_explain_refuses_a_repeated_step(session):
    scenario, graph_id = a_subject(session, min_nodes=5)
    with pytest.raises(BadRequest):
        session.explain(scenario, graph_id, [2, 2])


def test_explain_refuses_an_unknown_scenario_and_graph(session):
    from alertgraph.gen.explain import UnknownGraph, UnknownScenario

    with pytest.raises(UnknownScenario):
        session.explain("nowhere", 0)
    scenario, _ = a_subject(session)
    with pytest.raises(UnknownGraph):
        session.explain(scenario, 10_000_000)


def test_subject_cache_evicts_the_least_recently_used(gen_run):
    small = ExplainSession(gen_run, cache_size=1)
    try:
        scenario, first = a_subject(small)
        second = int(small.corpus.graph_ids[
            np.flatnonzero(small.corpus.graph_ids != first)[0]])
        small.subject(scenario, first)
        small.subject(scenario, second)
        assert list(small._subjects) == [(scenario, second)]
    finally:
        small.close()


# --------------------------------------------------------------------------
# the JSON-lines protocol


def drive(session, requests: list[dict]) -> list[dict]:
    """Run `serve` over a canned script, without a subprocess."""
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    serve(session, stdin=stdin, stdout=stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def test_protocol_echoes_ids_in_order(session):
    scenario, graph_id = a_subject(session)
    answers = drive(session, [
        {"id": 1, "op": "hello"},
        {"id": 2, "op": "ping"},
        {"id": 3, "op": "explain", "scenario": scenario, "graph_id": graph_id},
    ])
    assert [a["id"] for a in answers] == [1, 2, 3]
    assert all(a["ok"] for a in answers)
    assert answers[2]["result"]["graph_id"] == graph_id


def test_protocol_survives_bad_input_and_keeps_answering(session):
    scenario, graph_id = a_subject(session)
    stdin = io.StringIO(
        "not json at all\n"
        + json.dumps({"id": 2, "op": "wat"}) + "\n"
        + json.dumps({"id": 3, "op": "explain", "graph_id": 1}) + "\n"
        + json.dumps({"id": 4, "op": "explain", "scenario": scenario,
                      "graph_id": "four"}) + "\n"
        + "\n"
        + json.dumps({"id": 6, "op": "explain", "scenario": scenario,
                      "graph_id": graph_id}) + "\n")
    stdout = io.StringIO()
    assert serve(session, stdin=stdin, stdout=stdout) == 0
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [a["id"] for a in answers] == [None, 2, 3, 4, 6]
    assert [a["error"]["code"] for a in answers[:4]] == ["bad_request"] * 4
    assert answers[4]["ok"] is True


def test_protocol_reports_each_refusal_with_its_own_code(session):
    scenario, graph_id = a_subject(session, min_nodes=5)
    answers = drive(session, [
        {"id": 1, "op": "explain", "scenario": "nowhere", "graph_id": 0},
        {"id": 2, "op": "explain", "scenario": scenario, "graph_id": 10_000_000},
        {"id": 3, "op": "explain", "scenario": scenario, "graph_id": graph_id,
         "deleted": [2, 2]},
        {"id": 4, "op": "explain", "scenario": scenario, "graph_id": graph_id,
         "kinds": ["delete_universe"]},
    ])
    assert [a["error"]["code"] for a in answers] == [
        "unknown_scenario", "unknown_graph", "bad_request", "unsupported_kind"]
    # An unknown scenario must be answerable without opening any pickle.
    assert answers[0]["error"]["detail"]["available"]


def test_protocol_closes_on_request(session):
    scenario, graph_id = a_subject(session)
    answers = drive(session, [
        {"id": 1, "op": "close"},
        {"id": 2, "op": "explain", "scenario": scenario, "graph_id": graph_id},
    ])
    assert len(answers) == 1 and answers[0]["result"]["closed"] is True


def test_handle_optionally_returns_the_vectors(session):
    scenario, graph_id = a_subject(session)
    state = handle(session, {"op": "explain", "scenario": scenario,
                             "graph_id": graph_id, "with_embeddings": True})
    width = session.corpus.embeddings.shape[1]
    assert len(state["current"]["embedding"]) == width
    assert all(len(c["embedding"]) == width for c in state["candidates"])


# --------------------------------------------------------------------------
# against the real run


@pytest.mark.slow
def test_reproduces_a_real_runs_stored_lookup():
    """A subject at step zero must reproduce what the run already recorded.

    This is the assumption the whole page rests on: the worker re-derives a
    graph's embedding from the pickle, and if that lands anywhere other than
    where the training run put it, every distance the dashboard prints is
    measured against a corpus computed a different way.
    """
    run_dir = ROOT / "reports" / "gen-cross8-holdout-santos-shaw-long"
    if not (run_dir / "gallery.npz").exists():
        pytest.skip(f"no trained run at {run_dir}")

    with np.load(run_dir / "embeddings.npz", allow_pickle=False) as held_out:
        labels = held_out["labels"]
        scenarios = held_out["scenarios"]
        graph_ids = held_out["graph_ids"]
        n_nodes = held_out["n_nodes"]
        stored_predicted = held_out["gallery_predicted_trained"]
        stored_distance = held_out["gallery_pred_distance_trained"]
        stored_embeddings = held_out["emb_trained"]

    wanted = np.flatnonzero((labels != "benign") & (scenarios == "santos") & (n_nodes >= 8))
    if not len(wanted):
        pytest.skip("no suitable held-out graph in this run")
    row = int(wanted[np.argsort(-n_nodes[wanted])[0]])

    session = ExplainSession(run_dir)
    try:
        state = session.explain(str(scenarios[row]), int(graph_ids[row]),
                                with_embeddings=True)
        assert state["n_nodes"] == int(n_nodes[row])
        got = np.asarray(state["current"]["embedding"], dtype=np.float32)
        # Not bit-exact by design: `embed_all` batches on a node budget, so the
        # training run summed this graph's features in a different order. The
        # tolerance is the measured drift, not a guess.
        assert np.abs(got - stored_embeddings[row]).max() < 1e-5
        assert state["current"]["predicted"][str(session.best_k)] == str(stored_predicted[row])
        assert state["current"]["nn_distance"] == pytest.approx(
            float(stored_distance[row]), abs=1e-4)
    finally:
        session.close()
