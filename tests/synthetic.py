"""Builders for synthetic alerts in both real schemas."""

from __future__ import annotations

from datetime import datetime, timezone

from alertgraph.config import AlertGraphConfig, PROPERTY_PRESETS, PropertyConfig
from alertgraph.builder import build_alert_graphs
from alertgraph.parsing import parse_alert, sort_alerts
from alertgraph.properties import extract_all


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def wazuh(ts: float, *, label="benign", agent_ip="10.0.0.1", srcip=None, dstip=None,
          full_log="", description="rule", groups=(), decoder="json",
          location="/var/log/syslog", data=None, uid=None, **extra) -> dict:
    payload = {"srcip": srcip, "dstip": dstip}
    payload = {k: v for k, v in payload.items() if v is not None}
    if data:
        payload.update(data)
    record = {
        "source": "wazuh",
        "@timestamp": iso(ts),
        "id": uid or f"w{ts}",
        "label": label,
        "agent": {"ip": agent_ip, "name": "wazuh-client"},
        "rule": {"level": 5, "description": description, "groups": list(groups), "id": "1"},
        "decoder": {"name": decoder},
        "location": location,
        "full_log": full_log,
        "data": payload,
    }
    record.update(extra)
    return record


def aminer(ts: float, *, label="benign", aminer_id="10.0.0.1", raw="",
           name="AMiner: test", comp_type="NewMatchPathDetector",
           resources=("/var/log/syslog",), **extra) -> dict:
    record = {
        "source": "aminer",
        "label": label,
        "AMiner": {"ID": aminer_id},
        "AnalysisComponent": {
            "AnalysisComponentName": name,
            "AnalysisComponentType": comp_type,
            "TrainingMode": False,
        },
        "LogData": {
            "RawLogData": [raw] if raw else [],
            "Timestamps": [ts],
            "DetectionTimestamp": [ts],
            "LogResources": list(resources),
            "LogLinesCount": 1,
        },
    }
    record.update(extra)
    return record


def to_alerts(records, cfg: PropertyConfig | None = None):
    cfg = cfg or PropertyConfig()
    alerts = [parse_alert(r, i) for i, r in enumerate(records)]
    sort_alerts(alerts)
    extract_all(alerts, cfg)
    return alerts


def build(records, *, preset="full", properties: PropertyConfig | None = None, **overrides):
    properties = properties or PropertyConfig()
    alerts = to_alerts(records, properties)
    config = AlertGraphConfig(
        property_types=PROPERTY_PRESETS[preset], properties=properties, **overrides
    )
    return build_alert_graphs(alerts, config)


def chain(n: int, *, step: float = 1.0, srcip="10.9.9.9", t0: float = 1_000_000.0, label="benign"):
    return [wazuh(t0 + i * step, srcip=srcip, label=label, uid=f"c{i}") for i in range(n)]
