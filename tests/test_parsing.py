import json

import pytest

from alertgraph.parsing import (
    UNKNOWN_LABEL,
    _as_int,
    _flatten_str,
    load_alerts,
    parse_alert,
    parse_timestamp,
    sort_alerts,
)
from tests.synthetic import aminer, wazuh


def test_file_is_jsonl_not_json(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps(wazuh(1.0)) + "\n" + json.dumps(wazuh(2.0)) + "\n")
    with pytest.raises(json.JSONDecodeError):
        json.loads(path.read_text())
    alerts, diag = load_alerts(path)
    assert diag["n_parsed"] == 2


def test_blank_lines_skipped(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps(wazuh(1.0)) + "\n\n   \n" + json.dumps(wazuh(2.0)) + "\n")
    alerts, diag = load_alerts(path)
    assert diag["n_lines"] == 2 and len(alerts) == 2


def test_label_key_is_lowercase():
    """The sibling repos read `Label`, which silently yields label=None here."""
    record = wazuh(1.0)
    del record["label"]
    record["Label"] = "dirb"
    assert parse_alert(record, 0).label == UNKNOWN_LABEL
    record["label"] = "dirb"
    assert parse_alert(record, 0).label == "dirb"


def test_wazuh_timestamp_iso_z():
    record = wazuh(0.0)
    record["@timestamp"] = "2022-01-24T02:25:14.000000Z"
    assert parse_timestamp(record) == 1642991114.0  # 2022-01-24T02:25:14Z


def test_aminer_timestamp_is_min_of_timestamps():
    record = aminer(0.0)
    record["LogData"]["Timestamps"] = [30.0, 10.0, 20.0]
    assert parse_timestamp(record) == 10.0


def test_aminer_falls_back_to_detection_timestamp():
    record = aminer(0.0)
    record["LogData"]["Timestamps"] = []
    record["LogData"]["DetectionTimestamp"] = [7.0]
    assert parse_timestamp(record) == 7.0


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="unknown alert source"):
        parse_alert({"source": "snort"}, 0)


@pytest.mark.parametrize(
    "value,expected", [("5", 5), (5, 5), (5.9, 5), (None, 0), ("", 0), ("x", 0), (True, 0)]
)
def test_as_int_coerces_stringified_numerics(value, expected):
    assert _as_int(value) == expected


def test_flatten_str_handles_heterogeneous_affected_values():
    """AffectedLogAtomValues is str / list / float / absent across the corpus."""
    assert _flatten_str("a") == ["a"]
    assert _flatten_str(["a", ["b"], 1.0]) == ["a", "b"]
    assert _flatten_str(None) == []
    assert _flatten_str(1.0) == []


def test_data_id_is_status_only_for_web_accesslog():
    hit = parse_alert(wazuh(1.0, decoder="web-accesslog", data={"id": "404"}), 0)
    assert hit.http_status == 404
    miss = parse_alert(wazuh(1.0, decoder="snort", data={"id": "1:2024364:4"}), 0)
    assert miss.http_status is None


def test_ports_and_bytes_parsed_from_strings():
    alert = parse_alert(
        wazuh(1.0, data={"src_port": "443", "dest_port": "80",
                         "flow": {"bytes_toserver": "212", "bytes_toclient": "140"}}),
        0,
    )
    assert (alert.src_port, alert.dest_port) == (443, 80)
    assert (alert.bytes_toserver, alert.bytes_toclient) == (212, 140)


def test_sort_is_chronological_and_stable_on_ties():
    """Ties are the norm: 44,765 of 45,544 alerts in the full file share a
    timestamp, so tie order must come from file order, deterministically."""
    records = [wazuh(5.0, uid="c"), wazuh(1.0, uid="a"), wazuh(5.0, uid="b")]
    alerts = sort_alerts([parse_alert(r, i) for i, r in enumerate(records)])
    assert [a.uid for a in alerts] == ["a", "c", "b"]
    assert [a.idx for a in alerts] == [0, 1, 2]


def test_load_alerts_reports_inversions(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("\n".join(json.dumps(wazuh(t)) for t in (3.0, 1.0, 2.0)))
    _, diag = load_alerts(path)
    assert diag["n_inversions_in_input"] == 1


def test_limit_truncates(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("\n".join(json.dumps(wazuh(float(i))) for i in range(10)))
    alerts, _ = load_alerts(path, limit=3)
    assert len(alerts) == 3


def test_missing_full_log_tolerated():
    for value in (None, "", "   "):
        record = wazuh(1.0)
        record["full_log"] = value
        assert parse_alert(record, 0).raw_logs == ()
