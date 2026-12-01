"""Load AIT-ADS JSONL alert files and normalise the two alert schemas.

The dataset holds one JSON object per line (despite the `.json` extension) and
mixes two unrelated schemas discriminated by the top-level `source` field.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .patterns import LOG_PATH_IDS_TYPES

UNKNOWN_LABEL = "unknown"


def _as_int(value: object, default: int = 0) -> int:
    """Coerce a possibly-stringified numeric field. All `data.*` numbers in
    this corpus arrive as strings."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return default if math.isnan(value) else int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _as_str(value: object) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = str(value).strip()
    return text or None


def _flatten_str(value: object) -> list[str]:
    """One level of flattening, keeping strings only.

    `AnalysisComponent.AffectedLogAtomValues` is heterogeneous across the
    corpus: str 3,512 / list 41 / float 18 / absent 485.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, (list, tuple)):
                out.extend(x for x in item if isinstance(x, str))
        return out
    return []


@dataclass(slots=True)
class Alert:
    """A normalised alert. Deliberately holds no reference to the raw record
    beyond what the extractors and the node vectoriser need."""

    uid: str
    line_no: int
    source: str
    timestamp: float
    label: str

    name: str
    ids_type: str
    decoder: str | None
    log_resources: tuple[str, ...]
    rule_groups: tuple[str, ...]
    rule_level: int
    rule_firedtimes: int
    rule_frequency: int
    mitre_tactics: tuple[str, ...]

    http_method: str | None
    http_status: int | None
    http_length: int
    src_port: int
    dest_port: int
    l4_proto: str | None
    app_proto: str | None
    alert_severity: int
    bytes_toserver: int
    bytes_toclient: int
    pkts_toserver: int
    pkts_toclient: int
    url: str | None

    raw_logs: tuple[str, ...]
    extra_text: tuple[str, ...]
    has_previous_output: bool
    training_mode: bool
    n_affected_paths: int
    n_missing_chars: int
    log_lines_count: int

    # Populated by properties.extract_properties; always covers all six types.
    props: dict[str, frozenset[str]] = field(default_factory=dict)
    ip_origins: dict[str, frozenset[str]] = field(default_factory=dict)
    # Index in the chronologically sorted stream; assigned by sort_alerts.
    idx: int = -1

    # Structured sources the property extractors read. Kept as plain dicts so
    # the bulky original record can be dropped after parsing.
    fields: dict = field(default_factory=dict)


def iter_jsonl(path: str | Path, *, limit: int | None = None) -> Iterator[tuple[int, dict]]:
    """Stream (line_no, record) pairs. Never loads the whole file."""
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            yield line_no, json.loads(line)
            if limit is not None and line_no + 1 >= limit:
                return


def parse_timestamp(record: dict) -> float:
    if record.get("source") == "aminer":
        stamps = record.get("LogData", {}).get("Timestamps") or []
        numeric = [float(s) for s in stamps if isinstance(s, (int, float))]
        if numeric:
            return min(numeric)
        detect = record.get("LogData", {}).get("DetectionTimestamp") or []
        numeric = [float(s) for s in detect if isinstance(s, (int, float))]
        if numeric:
            return min(numeric)
        raise ValueError("aminer alert has no usable timestamp")
    raw = record.get("@timestamp")
    if not raw:
        raise ValueError("wazuh alert has no @timestamp")
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()


def derive_ids_type(record: dict) -> str:
    """Map an alert onto a coarse sensor type shared by both schemas."""
    if record.get("source") == "aminer":
        return "aminer"
    groups = {str(g).lower() for g in record.get("rule", {}).get("groups", [])}
    for candidate in ("suricata", "dovecot", "apache", "sshd"):
        if candidate in groups:
            return candidate
    location = str(record.get("location") or "").lower()
    for fragment, ids_type in LOG_PATH_IDS_TYPES:
        if fragment in location:
            return ids_type
    return "other_wazuh"


def alert_name(record: dict) -> str:
    if record.get("source") == "aminer":
        return str(record.get("AnalysisComponent", {}).get("AnalysisComponentName") or "aminer")
    data = record.get("data") or {}
    signature = data.get("alert", {}).get("signature") if isinstance(data.get("alert"), dict) else None
    return str(signature or record.get("rule", {}).get("description") or "unknown")


def _log_resources_ids_type(resources: Sequence[str]) -> str:
    for resource in resources:
        low = resource.lower()
        for fragment, ids_type in LOG_PATH_IDS_TYPES:
            if fragment in low:
                return ids_type
    return "aminer"


def parse_wazuh_alert(record: dict, line_no: int) -> Alert:
    data = record.get("data") or {}
    rule = record.get("rule") or {}
    http = data.get("http") if isinstance(data.get("http"), dict) else {}
    flow = data.get("flow") if isinstance(data.get("flow"), dict) else {}
    suri = data.get("alert") if isinstance(data.get("alert"), dict) else {}
    tls = data.get("tls") if isinstance(data.get("tls"), dict) else {}
    decoder = record.get("decoder") or {}

    full_log = _as_str(record.get("full_log"))
    previous = _as_str(record.get("previous_output"))
    raw_logs = tuple(x for x in (full_log, previous) if x)

    location = _as_str(record.get("location"))

    # data.id is the HTTP status code on web-accesslog alerts and a Snort
    # signature id elsewhere -- only trust it in the former case.
    status = _as_int(http.get("status"), -1)
    if status < 0 and decoder.get("name") == "web-accesslog":
        candidate = str(data.get("id") or "")
        if candidate.isdigit() and len(candidate) == 3:
            status = int(candidate)

    return Alert(
        uid=str(record.get("id") or f"wazuh:{line_no}"),
        line_no=line_no,
        source="wazuh",
        timestamp=parse_timestamp(record),
        label=str(record.get("label") or UNKNOWN_LABEL),
        name=alert_name(record),
        ids_type=derive_ids_type(record),
        decoder=_as_str(decoder.get("parent") or decoder.get("name")),
        log_resources=(location,) if location else (),
        rule_groups=tuple(str(g) for g in rule.get("groups", []) if isinstance(g, str)),
        rule_level=_as_int(rule.get("level")),
        rule_firedtimes=_as_int(rule.get("firedtimes")),
        rule_frequency=_as_int(rule.get("frequency")),
        mitre_tactics=tuple(
            str(t) for t in (rule.get("mitre", {}) or {}).get("tactic", []) if isinstance(t, str)
        ),
        http_method=_as_str(http.get("http_method") or data.get("protocol")),
        http_status=status if status >= 0 else None,
        http_length=_as_int(http.get("length")),
        src_port=_as_int(data.get("src_port") or data.get("srcport")),
        dest_port=_as_int(data.get("dest_port") or data.get("dstport")),
        l4_proto=_as_str(data.get("proto")),
        app_proto=_as_str(data.get("app_proto")),
        alert_severity=_as_int(suri.get("severity")),
        bytes_toserver=_as_int(flow.get("bytes_toserver")),
        bytes_toclient=_as_int(flow.get("bytes_toclient")),
        pkts_toserver=_as_int(flow.get("pkts_toserver")),
        pkts_toclient=_as_int(flow.get("pkts_toclient")),
        url=_as_str(http.get("url") or data.get("url")),
        raw_logs=raw_logs,
        extra_text=(),
        has_previous_output=previous is not None,
        training_mode=False,
        n_affected_paths=0,
        n_missing_chars=0,
        log_lines_count=len(raw_logs),
        fields={
            "agent_ip": _as_str((record.get("agent") or {}).get("ip")),
            "ips": [
                _as_str(data.get(k))
                for k in ("srcip", "dstip", "src_ip", "dest_ip", "dst_ip")
            ],
            "hostname": _as_str((record.get("predecoder") or {}).get("hostname")),
            "http_hostname": _as_str(http.get("hostname")),
            "sni": _as_str(tls.get("sni")),
            "redirect": _as_str(http.get("redirect")),
            "url": _as_str(http.get("url") or data.get("url")),
            "users": [_as_str(data.get("srcuser")), _as_str(data.get("dstuser"))],
            "flow_id": _as_str(data.get("flow_id")),
        },
    )


def parse_aminer_alert(record: dict, line_no: int) -> Alert:
    comp = record.get("AnalysisComponent") or {}
    log_data = record.get("LogData") or {}
    raw_logs = tuple(x for x in _flatten_str(log_data.get("RawLogData")) if x)
    resources = tuple(x for x in _flatten_str(log_data.get("LogResources")) if x)
    affected_values = tuple(_flatten_str(comp.get("AffectedLogAtomValues")))
    comp_type = _as_str(comp.get("AnalysisComponentType"))

    return Alert(
        uid=f"aminer:{line_no}",
        line_no=line_no,
        source="aminer",
        timestamp=parse_timestamp(record),
        label=str(record.get("label") or UNKNOWN_LABEL),
        name=alert_name(record),
        ids_type=_log_resources_ids_type(resources),
        decoder=comp_type,
        log_resources=resources,
        rule_groups=("aminer",) + ((comp_type.lower(),) if comp_type else ()),
        rule_level=0,
        rule_firedtimes=0,
        rule_frequency=0,
        mitre_tactics=(),
        http_method=None,
        http_status=None,
        http_length=0,
        src_port=0,
        dest_port=0,
        l4_proto=None,
        app_proto=None,
        alert_severity=0,
        bytes_toserver=0,
        bytes_toclient=0,
        pkts_toserver=0,
        pkts_toclient=0,
        url=None,
        raw_logs=raw_logs,
        extra_text=affected_values,
        has_previous_output=False,
        training_mode=bool(comp.get("TrainingMode")),
        n_affected_paths=len(_flatten_str(comp.get("AffectedLogAtomPaths"))),
        n_missing_chars=len(_flatten_str(comp.get("MissingCharacters"))),
        log_lines_count=_as_int(log_data.get("LogLinesCount"), len(raw_logs)),
        fields={
            "agent_ip": _as_str((record.get("AMiner") or {}).get("ID")),
            "ips": [],
            "hostname": None,
            "http_hostname": None,
            "sni": None,
            "redirect": None,
            "url": None,
            "users": [],
            "flow_id": None,
        },
    )


def parse_alert(record: dict, line_no: int) -> Alert:
    source = record.get("source")
    if source == "wazuh":
        return parse_wazuh_alert(record, line_no)
    if source == "aminer":
        return parse_aminer_alert(record, line_no)
    raise ValueError(f"unknown alert source {source!r} on line {line_no}")


def sort_alerts(alerts: list[Alert]) -> list[Alert]:
    """Chronological sort with deterministic tie-breaking.

    Ties are the norm here, not an edge case: 44,765 of the 45,544 alerts in
    the full file share a timestamp with another alert (Wazuh's `@timestamp`
    has second resolution, and the largest tie group is 712). Sorting on
    (timestamp, line_no) keeps file order within a tie, which is the original
    chronological order.
    """
    alerts.sort(key=lambda a: (a.timestamp, a.line_no))
    for idx, alert in enumerate(alerts):
        alert.idx = idx
    return alerts


def load_alerts(path: str | Path, *, limit: int | None = None,
                drop_training_mode: bool = True,
                progress=None) -> tuple[list[Alert], dict]:
    """Parse a JSONL alert file into a chronologically sorted alert list.

    `drop_training_mode` discards AMiner alerts fired while a detector (e.g.
    NewMatchPathDetector) is still building its baseline model -- these are
    not real anomaly detections, just AMiner learning what "normal" looks
    like, so by default they never reach graph construction.
    """
    alerts: list[Alert] = []
    errors: list[tuple[int, str]] = []
    n_lines = 0
    n_dropped_training_mode = 0
    task = progress.task("reading alerts", limit) if progress else None
    try:
        for line_no, record in iter_jsonl(path, limit=limit):
            n_lines += 1
            try:
                alert = parse_alert(record, line_no)
            except (ValueError, KeyError, TypeError) as exc:
                errors.append((line_no, str(exc)))
            else:
                if drop_training_mode and alert.training_mode:
                    n_dropped_training_mode += 1
                else:
                    alerts.append(alert)
            if task is not None:
                task.update()
    finally:
        if task is not None:
            task.close()

    raw_order = [a.timestamp for a in alerts]
    n_inversions = sum(1 for i in range(len(raw_order) - 1) if raw_order[i] > raw_order[i + 1])
    sort_alerts(alerts)

    stamps = [a.timestamp for a in alerts]
    diagnostics = {
        "path": str(path),
        "n_lines": n_lines,
        "n_parsed": len(alerts),
        "n_parse_errors": len(errors),
        "parse_errors": errors[:20],
        "n_dropped_training_mode": n_dropped_training_mode,
        "n_inversions_in_input": n_inversions,
        "n_distinct_timestamps": len(set(stamps)),
        "t_start": min(stamps) if stamps else None,
        "t_end": max(stamps) if stamps else None,
    }
    return alerts, diagnostics
