import math
from collections import Counter

import pytest

from alertgraph.builder import build_alert_graphs
from alertgraph.burst import merge_bursts
from alertgraph.config import PROPERTY_PRESETS, PROPERTY_TYPES, AlertGraphConfig
from alertgraph.features import NodeFeatureSchema, encode_edge, vectorise_graphs
from alertgraph.naming import config_slug
from tests.synthetic import to_alerts, wazuh


def cfg(preset="minimal", **overrides):
    return AlertGraphConfig(property_types=PROPERTY_PRESETS[preset], **overrides)


def scan(ts, **kw):
    kw.setdefault("srcip", "10.0.0.9")
    kw.setdefault("description", "dirb probe")
    return wazuh(ts, uid=kw.pop("uid", f"s{ts}"), **kw)


# --- merge_bursts ----------------------------------------------------------
def test_repeats_within_gap_merge_into_one_burst():
    alerts = to_alerts([scan(0.0), scan(4.0, label="dirb"), scan(9.0, label="dirb")])
    (burst,) = merge_bursts(alerts, cfg(), gap=10.0)
    assert burst.count == 3
    assert (burst.first_ts, burst.last_ts) == (alerts[0].timestamp, alerts[2].timestamp)
    assert burst.duration == pytest.approx(9.0)
    assert burst.label_counts == Counter({"dirb": 2, "benign": 1})
    assert burst.label == "dirb"
    assert burst.members == [a.uid for a in alerts]


def test_gap_is_measured_from_last_alert_not_first():
    # Each step is within 10 s of the previous one, the whole run is not.
    alerts = to_alerts([scan(float(t)) for t in range(0, 50, 8)])
    assert [b.count for b in merge_bursts(alerts, cfg(), gap=10.0)] == [7]


def test_gap_larger_than_threshold_splits():
    alerts = to_alerts([scan(0.0), scan(5.0), scan(16.0), scan(17.0)])
    assert [b.count for b in merge_bursts(alerts, cfg(), gap=10.0)] == [2, 2]


def test_different_rule_name_splits():
    alerts = to_alerts([scan(0.0), scan(1.0, description="other rule"), scan(2.0)])
    bursts = merge_bursts(alerts, cfg(), gap=10.0)
    assert [(b.name, b.count) for b in bursts] == [("dirb probe", 2), ("other rule", 1)]


def test_different_keys_split():
    alerts = to_alerts([scan(0.0), scan(1.0, srcip="10.0.0.8"), scan(2.0)])
    bursts = merge_bursts(alerts, cfg(), gap=10.0)
    assert [b.count for b in bursts] == [2, 1]


def test_keys_only_count_for_enabled_types():
    """A flow id differs, but it only splits when the preset links on it."""
    alerts = to_alerts([scan(0.0, data={"flow_id": "1"}), scan(1.0, data={"flow_id": "2"})])
    assert len(merge_bursts(alerts, cfg("minimal"), gap=10.0)) == 1
    assert len(merge_bursts(alerts, cfg("linked4"), gap=10.0)) == 2


def test_bursts_are_in_first_timestamp_order():
    records = [scan(0.0), scan(1.0, description="b"), scan(2.0), scan(3.0, description="c"),
               scan(30.0), scan(31.0, description="b")]
    bursts = merge_bursts(to_alerts(records), cfg(), gap=10.0)
    starts = [b.first_ts for b in bursts]
    assert starts == sorted(starts)
    assert [(b.name, b.count) for b in bursts] == [
        ("dirb probe", 2), ("b", 1), ("c", 1), ("dirb probe", 1), ("b", 1)]


def test_counters_are_aggregated_not_copied():
    alerts = to_alerts([scan(0.0), scan(1.0), scan(2.0)])
    for i, a in enumerate(alerts):
        a.bytes_toserver = 100 * (i + 1)
        a.alert_severity = i + 1
    (burst,) = merge_bursts(alerts, cfg(), gap=10.0)
    assert burst.bytes_toserver == 600
    assert burst.alert_severity == 3


# --- builder on bursts -----------------------------------------------------
def test_dt_is_measured_from_burst_end():
    """A 300 s burst still links to an alert 5 s after it ends (cutoff 10 s)."""
    records = [scan(float(t)) for t in range(0, 301, 5)]
    records.append(scan(305.0, description="login"))
    config = cfg(time_cutoff=10.0, burst_merge=True)
    units = merge_bursts(to_alerts(records), config, gap=config.burst_gap)
    assert [u.count for u in units] == [61, 1]
    graphs, diag = build_alert_graphs(units, config)
    assert diag.n_edges == 1
    (graph,) = graphs
    assert graph.edges[0, 1]["dt"] == pytest.approx(5.0)
    assert graph.nodes[0]["count"] == 61
    assert graph.graph["duration_s"] == pytest.approx(305.0)


def test_graph_labels_and_retention_count_alerts_not_nodes():
    records = [scan(0.0, label="dirb"), scan(1.0, label="dirb"), scan(2.0, label="dirb"),
               scan(3.0, description="login", label="benign")]
    config = cfg(burst_merge=True)
    units = merge_bursts(to_alerts(records), config, gap=10.0)
    (graph,), diag = build_alert_graphs(units, config)
    assert graph.graph["label_counts"] == Counter({"dirb": 3, "benign": 1})
    assert graph.graph["y"] == "dirb"
    assert graph.graph["purity"] == pytest.approx(0.75)
    assert (diag.n_nodes_kept, diag.n_alerts_kept) == (2, 4)


def test_burst_node_features():
    alerts = to_alerts([scan(0.0), scan(4.0), scan(8.0), scan(9.0, description="login")])
    config = cfg(burst_merge=True)
    units = merge_bursts(alerts, config, gap=10.0)
    graphs, _ = build_alert_graphs(units, config)
    schema = NodeFeatureSchema().fit(alerts)
    vectorise_graphs(graphs, units, schema)
    seg = {s.name: s.offset for s in schema.layout}
    burst_x, single_x = (graphs[0].nodes[n]["x"] for n in (0, 1))
    assert burst_x[seg["log_count"]] == pytest.approx(math.log1p(2))
    assert burst_x[seg["log_duration"]] == pytest.approx(math.log1p(8))
    assert burst_x[seg["log_mean_gap"]] == pytest.approx(math.log1p(4))
    assert all(single_x[seg[k]] == 0.0 for k in ("log_count", "log_duration", "log_mean_gap"))


# --- linked4 preset ----------------------------------------------------------
def test_linked4_sets_correlation_id_and_domain_columns():
    records = [
        wazuh(1.0, agent_ip=None, data={"flow_id": "77"}, uid="a"),
        wazuh(2.0, agent_ip=None, data={"flow_id": "77"}, uid="b"),
        wazuh(3.0, agent_ip=None, full_log="GET http://evil-site.com/x", uid="c"),
        wazuh(4.0, agent_ip=None, full_log="GET http://evil-site.com/y", uid="d"),
    ]
    graphs, diag = build_alert_graphs(to_alerts(records), cfg("linked4"))
    assert diag.edges_per_type["product_correlation_id"] == 1
    assert diag.edges_per_type["domain"] == 1
    cols = {t: PROPERTY_TYPES.index(t) for t in ("product_correlation_id", "domain")}
    vecs = [encode_edge(d) for g in graphs for _, _, d in g.edges(data=True)]
    assert any(v[cols["product_correlation_id"]] == 1.0 for v in vecs)
    assert any(v[cols["domain"]] == 1.0 for v in vecs)


def test_run_name_carries_burst_gap():
    assert "burst10" in config_slug(cfg(burst_merge=True), ("linked4",))
    assert "burst" not in config_slug(cfg(), ("minimal", "full"))
    assert "p-" not in config_slug(cfg(), ("minimal", "full"))
