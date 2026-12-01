import networkx as nx
import pytest

from alertgraph.builder import graph_label
from alertgraph.config import PropertyConfig
from tests.synthetic import aminer, build, chain, wazuh


def test_empty_stream():
    graphs, diag = build([])
    assert graphs == [] and diag.n_nodes == 0


def test_shared_ip_creates_one_directed_edge():
    graphs, _ = build([wazuh(1.0, srcip="10.0.0.9", uid="a"),
                       wazuh(2.0, srcip="10.0.0.9", uid="b")], min_size=2)
    graph = graphs[0]
    assert graph.number_of_edges() == 1
    (u, v), = graph.edges()
    assert u < v
    assert graph.nodes[u]["alert_uid"] == "a" and graph.nodes[v]["alert_uid"] == "b"


def test_two_property_types_produce_a_single_edge():
    """The paper's requirement: one edge carrying all matched properties, not
    a multi-graph."""
    records = [
        wazuh(1.0, srcip="10.0.0.9", full_log="user=<jhall>"),
        wazuh(2.0, srcip="10.0.0.9", full_log="user=<jhall>"),
    ]
    graphs, _ = build(records)
    graph = graphs[0]
    assert not graph.is_multigraph()
    assert graph.number_of_edges() == 1
    data = graph.edges[0, 1]
    assert data["matched_types"] == frozenset({"ip", "user"})
    assert data["n_shared_types"] == 2
    assert data["matched_values"]["user"] == ("jhall",)


def test_two_values_of_one_type_produce_a_single_edge():
    records = [
        wazuh(1.0, agent_ip="10.0.0.1", srcip="10.0.0.2"),
        wazuh(2.0, agent_ip="10.0.0.1", srcip="10.0.0.2"),
    ]
    graphs, _ = build(records)
    data = graphs[0].edges[0, 1]
    assert graphs[0].number_of_edges() == 1
    assert data["matched_types"] == frozenset({"ip"})
    assert data["n_shared_values"] == 2
    assert data["ip_origins"] == frozenset({"agent", "src_dest"})


@pytest.mark.parametrize("dt,linked", [(29.999, True), (30.0, True), (30.001, False)])
def test_dt_boundary_is_inclusive(dt, linked):
    records = [wazuh(1000.0, srcip="10.0.0.9"), wazuh(1000.0 + dt, srcip="10.0.0.9")]
    graphs, diag = build(records)
    assert (diag.n_edges == 1) is linked


def test_chain_not_clique():
    """Linking is to the most recent node only, so N alerts give N-1 edges."""
    graphs, diag = build(chain(5), max_size=100)
    assert diag.n_edges == 4
    assert graphs[0].number_of_edges() == 4


def test_frontier_advances_past_a_stale_head():
    # Distinct agent IPs so the only shared timeline is srcip.
    records = [wazuh(0.0, agent_ip="10.1.0.1", srcip="10.0.0.9", uid="a"),
               wazuh(100.0, agent_ip="10.1.0.2", srcip="10.0.0.9", uid="b"),
               wazuh(110.0, agent_ip="10.1.0.3", srcip="10.0.0.9", uid="c")]
    graphs, diag = build(records)
    assert diag.n_edges == 1
    assert diag.n_edges_suppressed_by_dt == 1
    assert [n for _, n in graphs[0].nodes(data="alert_uid")] == ["b", "c"]


def test_result_is_a_dag_with_increasing_node_ids():
    records = []
    for i in range(300):
        records.append(wazuh(1000.0 + i * 0.1, srcip=f"10.0.0.{i % 7}",
                             full_log=f"user=<u{i % 5}> session=<s{i % 11}>"))
        records.append(aminer(1000.0 + i * 0.1, aminer_id=f"10.0.0.{i % 3}",
                              raw=f"Jan 24 03:56:47 h{i % 4} sshd[1]: from 10.0.0.{i % 7}"))
    graphs, _ = build(records, max_size=10_000)
    for graph in graphs:
        assert nx.is_directed_acyclic_graph(graph)
        assert all(u < v for u, v in graph.edges())


def test_dag_holds_when_all_timestamps_are_tied():
    graphs, _ = build(chain(20, step=0.0), max_size=100)
    graph = graphs[0]
    assert nx.is_directed_acyclic_graph(graph)
    assert all(d["dt"] == 0.0 for _, _, d in graph.edges(data=True))
    assert graph.number_of_edges() == 19


def test_no_self_loop_when_value_is_both_host_and_domain():
    record = wazuh(1.0, predecoder={"hostname": "mail"},
                   data={"http": {"hostname": "mail"}})
    graphs, _ = build([record, record])
    assert graphs
    for graph in graphs:
        assert not list(nx.selfloop_edges(graph))


def test_unsorted_input_is_sorted():
    ordered = build([wazuh(1.0, srcip="10.0.0.9", uid="a"),
                     wazuh(2.0, srcip="10.0.0.9", uid="b")])[0][0]
    shuffled = build([wazuh(2.0, srcip="10.0.0.9", uid="b"),
                      wazuh(1.0, srcip="10.0.0.9", uid="a")])[0][0]
    assert [n for _, n in ordered.nodes(data="alert_uid")] == \
           [n for _, n in shuffled.nodes(data="alert_uid")]


def test_min_size_filter():
    records = [wazuh(1.0, srcip="10.0.0.1"), wazuh(500.0, srcip="10.0.0.2")]
    assert build(records, min_size=2)[0] == []
    assert len(build(records, min_size=1)[0]) == 2


def test_max_size_drop_policy():
    graphs, diag = build(chain(10), min_size=2, max_size=5, oversize_policy="drop")
    assert graphs == []
    assert diag.dropped_oversize_sizes == [10]
    assert diag.lost_label_counts["benign"] == 10


def test_max_size_keep_policy():
    graphs, _ = build(chain(10), min_size=2, max_size=5, oversize_policy="keep")
    assert len(graphs) == 1 and graphs[0].number_of_nodes() == 10


def test_max_size_split_policy_conserves_nodes():
    graphs, _ = build(chain(10, step=0.0), min_size=1, max_size=3,
                      oversize_policy="split")
    assert all(g.number_of_nodes() <= 3 for g in graphs)
    assert sum(g.number_of_nodes() for g in graphs) == 10
    uids = [n for g in graphs for _, n in g.nodes(data="alert_uid")]
    assert len(uids) == len(set(uids))


def test_min_size_still_applies_to_split_pieces():
    """10 nodes chunked by 3 gives 3+3+3+1; the trailing singleton is filtered."""
    graphs, _ = build(chain(10, step=0.0), min_size=2, max_size=3,
                      oversize_policy="split")
    assert [g.number_of_nodes() for g in graphs] == [3, 3, 3]


def test_split_terminates_on_all_tied_timestamps():
    graphs, _ = build(chain(30, step=0.0), min_size=1, max_size=4, oversize_policy="split")
    assert sum(g.number_of_nodes() for g in graphs) == 30
    assert all(g.number_of_nodes() <= 4 for g in graphs)


def test_nodes_relabelled_chronologically():
    graphs, _ = build(chain(6), max_size=100)
    graph = graphs[0]
    assert sorted(graph.nodes) == list(range(6))
    stamps = [graph.nodes[n]["ts"] for n in sorted(graph.nodes)]
    assert stamps == sorted(stamps)


def test_graph_ids_are_stable_and_chronological():
    records = chain(3, t0=1000.0) + chain(3, t0=9000.0, srcip="10.8.8.8")
    graphs, _ = build(records, max_size=100)
    assert [g.graph["graph_id"] for g in graphs] == [0, 1]
    assert graphs[0].graph["t_start"] < graphs[1].graph["t_start"]


def test_disabled_property_type_creates_no_edges():
    """A domain-only link exists under `full` but not under `minimal`."""
    records = [wazuh(1.0, agent_ip="10.0.0.1", data={"http": {"hostname": "a.example.com"}}),
               wazuh(2.0, agent_ip="10.0.0.2", data={"http": {"hostname": "a.example.com"}})]
    assert build(records, preset="minimal")[1].n_edges == 0
    assert build(records, preset="full")[1].n_edges == 1


def test_ip_origin_filter_excludes_agent_links():
    records = [wazuh(1.0, agent_ip="10.0.0.1"), wazuh(2.0, agent_ip="10.0.0.1")]
    assert build(records)[1].n_edges == 1
    only_net = PropertyConfig(ip_origins=frozenset({"src_dest"}))
    assert build(records, properties=only_net)[1].n_edges == 0


def test_merged_ip_origins_link_agent_to_src():
    records = [wazuh(1.0, agent_ip="10.0.0.9"), wazuh(2.0, agent_ip="10.0.0.1",
                                                      srcip="10.0.0.9")]
    assert build(records)[1].n_edges == 0
    merged = PropertyConfig(ip_origin_in_key=False)
    assert build(records, properties=merged)[1].n_edges == 1


def test_edge_attribute_schema():
    graphs, _ = build(chain(2))
    data = graphs[0].edges[0, 1]
    assert set(data) == {"matched_types", "matched_values", "ip_origins", "dt",
                         "n_shared_types", "n_shared_values"}


def test_diagnostics_reconcile():
    _, diag = build(chain(50), max_size=1000)
    assert diag.n_lookups == diag.n_frontier_misses + diag.n_edges_suppressed_by_dt + \
        sum(diag.shared_value_counts.elements())


def test_max_key_share_blocks_hub_but_keeps_real_links():
    """`wazuh()` defaults every record to the same `agent_ip` -- the sensor,
    not a scenario identity. Left unfiltered it glues two unrelated users'
    alerts into one graph; a hub cap should split them back apart."""
    records = [
        wazuh(1.0, full_log="user=<alice>"),
        wazuh(2.0, full_log="user=<alice>"),
        wazuh(3.0, full_log="user=<bob>"),
        wazuh(4.0, full_log="user=<bob>"),
    ]
    unfiltered, _ = build(records, preset="minimal", min_size=2)
    assert len(unfiltered) == 1
    assert unfiltered[0].number_of_nodes() == 4

    filtered, diag = build(records, preset="minimal", min_size=2, max_key_share=0.5)
    assert sorted(g.number_of_nodes() for g in filtered) == [2, 2]
    assert diag.n_hub_key_matches_dropped == 4
    assert any(ptype == "ip" and key.startswith("10.0.0.1") for ptype, key, _ in diag.hub_keys)


def test_max_key_share_one_disables_filtering():
    records = [wazuh(1.0, srcip="10.0.0.9"), wazuh(2.0, srcip="10.0.0.9")]
    graphs, diag = build(records, max_key_share=1.0)
    assert graphs[0].number_of_edges() == 1
    assert diag.hub_keys == [] and diag.n_hub_key_matches_dropped == 0


# --- labelling ------------------------------------------------------------
def test_majority_non_benign_beats_benign_majority():
    assert graph_label(["benign"] * 8 + ["dirb"] * 2) == "dirb"


def test_all_benign_is_benign():
    assert graph_label(["benign"] * 3) == "benign"


def test_non_benign_tie_is_deterministic():
    assert graph_label(["dirb", "dirb", "wpscan", "wpscan"]) == "dirb"


def test_label_counts_always_stored_including_benign():
    records = [wazuh(1.0, srcip="10.0.0.9", label="benign"),
               wazuh(2.0, srcip="10.0.0.9", label="dirb")]
    graph = build(records)[0][0]
    assert graph.graph["y"] == "dirb"
    assert dict(graph.graph["label_counts"]) == {"benign": 1, "dirb": 1}
    assert graph.graph["purity"] == 0.5
    assert graph.graph["y_purity"] == 0.5
