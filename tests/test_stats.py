import json

import pytest

from alertgraph.config import PROPERTY_PRESETS, AlertGraphConfig
from alertgraph.builder import build_alert_graphs
from alertgraph.stats import (
    compare,
    compute_stats,
    distribution,
    format_summary,
    per_graph_rows,
    write_csv,
    write_json,
)
from tests.synthetic import chain, to_alerts, wazuh


def make(records, **overrides):
    alerts = to_alerts(records)
    config = AlertGraphConfig(property_types=PROPERTY_PRESETS["full"], **overrides)
    graphs, diag = build_alert_graphs(alerts, config)
    return graphs, compute_stats(graphs, alerts, config, diag, "full"), diag


def test_distribution_on_known_values():
    dist = distribution(list(range(1, 101)))
    assert dist["n"] == 100 and dist["min"] == 1 and dist["max"] == 100
    assert dist["p50"] == pytest.approx(50.5)


def test_distribution_empty_is_all_none():
    dist = distribution([])
    assert dist["n"] == 0 and dist["p50"] is None and dist["mean"] is None


def test_counts_reconcile():
    _, report, diag = make(chain(10), min_size=2, max_size=4)
    comp = report["components"]
    assert comp["n_kept"] + comp["n_dropped_small"] + comp["n_dropped_oversize"] \
        + diag.n_split_sources == comp["n_total"]
    assert comp["n_nodes_kept"] + comp["n_alerts_lost"] == 10


def test_label_counts_reconcile():
    records = chain(4, label="dirb") + chain(4, t0=9000.0, srcip="10.8.8.8", label="benign")
    _, report, _ = make(records, max_size=100)
    nodes_per_label = report["labels"]["nodes_per_label"]
    assert sum(nodes_per_label.values()) == report["components"]["n_nodes_kept"]
    assert nodes_per_label == {"benign": 4, "dirb": 4}


def test_per_graph_rows_expose_label_counts():
    """The per-graph, per-label node count the task asks for."""
    records = [wazuh(1.0, srcip="10.0.0.9", label="benign"),
               wazuh(2.0, srcip="10.0.0.9", label="dirb"),
               wazuh(3.0, srcip="10.0.0.9", label="dirb")]
    graphs, _, _ = make(records, max_size=100)
    row = per_graph_rows(graphs, "full")[0]
    assert row["n_nodes"] == 3 and row["y"] == "dirb"
    assert json.loads(row["label_counts_json"]) == {"benign": 1, "dirb": 2}
    assert row["label_benign"] == 1 and row["label_dirb"] == 2
    assert row["purity"] == pytest.approx(2 / 3)


def test_property_coverage_matches_manual_count():
    records = [wazuh(1.0, srcip="10.0.0.1"), wazuh(2.0, full_log="user=<jhall>")]
    _, report, _ = make(records, min_size=1)
    coverage = report["property_coverage"]
    assert coverage["ip"]["n_alerts_with_value"] == 2
    assert coverage["user"]["n_alerts_with_value"] == 1
    assert coverage["email"]["n_alerts_with_value"] == 0


def test_warning_emitted_on_low_retention():
    _, report, _ = make(chain(50), min_size=2, max_size=5, oversize_policy="drop")
    assert report["components"]["node_retention"] == 0.0
    assert any("node_retention" in w for w in report["warnings"])
    assert any("absent from every kept graph" in w for w in report["warnings"])


def test_zero_graphs_does_not_crash():
    _, report, _ = make(chain(50), min_size=2, max_size=5)
    assert report["graphs"]["n_graphs"] == 0
    assert report["graphs"]["nodes"]["p50"] is None
    assert report["labels"]["graphs_per_label"] == {}


def test_report_is_json_serialisable(tmp_path):
    _, report, _ = make(chain(6), max_size=100)
    path = write_json(report, tmp_path / "r.json")
    reloaded = json.loads(path.read_text())
    assert reloaded["preset"] == "full"
    assert reloaded["enabled_types"] == sorted(PROPERTY_PRESETS["full"])


def test_csv_written_with_header(tmp_path):
    graphs, _, _ = make(chain(6), max_size=100)
    path = write_csv(per_graph_rows(graphs, "full"), tmp_path / "g.csv")
    lines = path.read_text().splitlines()
    assert lines[0].startswith("graph_id,preset,n_nodes,n_edges")
    assert len(lines) == len(graphs) + 1


def test_empty_csv_is_written(tmp_path):
    path = write_csv([], tmp_path / "g.csv")
    assert path.exists() and path.read_text() == ""


def test_compare_and_summary_mention_both_presets():
    alerts = to_alerts(chain(6))
    reports = {}
    for preset in ("minimal", "full"):
        config = AlertGraphConfig(property_types=PROPERTY_PRESETS[preset], max_size=100)
        graphs, diag = build_alert_graphs(alerts, config)
        reports[preset] = compute_stats(graphs, alerts, config, diag, preset)
    comparison = compare(reports)
    assert set(comparison["n_graphs"]) == {"minimal", "full"}
    text = format_summary(reports, {"path": "x", "n_parsed": 6, "n_parse_errors": 0,
                                    "n_distinct_timestamps": 6, "n_inversions_in_input": 0})
    assert "[minimal]" in text and "[full]" in text and "graphs/label" in text
