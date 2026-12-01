"""Node and edge vectorisation -- the paper's v : A -> R^n step.

Vectorisation is a separate pass over the built graphs, so the vocabularies can
be fitted over the whole alert stream (or a training split) before encoding.
Node vectors never see the alert label.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .config import PROPERTY_TYPES, FeatureConfig
from .parsing import Alert
from .patterns import HTTP_METHODS, IDS_TYPES, WELL_KNOWN_PORTS

IP_ORIGIN_ORDER: tuple[str, ...] = ("agent", "src_dest")
EDGE_DIM: int = len(PROPERTY_TYPES) + len(IP_ORIGIN_ORDER) + 2


@dataclass(frozen=True, slots=True)
class Segment:
    name: str
    offset: int
    width: int
    kind: str  # onehot | multihot | scalar


class Vocabulary:
    """Frequency-ordered categorical vocabulary with an optional OOV bucket."""

    def __init__(self, name: str, *, max_size: int, oov_mode: str = "bucket") -> None:
        self.name = name
        self.max_size = max_size
        self.oov_mode = oov_mode
        self._counts: Counter = Counter()
        self.values: tuple[str, ...] = ()
        self._index: dict[str, int] = {}

    def partial_fit(self, values: Iterable[str]) -> "Vocabulary":
        """Accumulate counts without finalising, so a schema can be fitted
        across several files without holding them all in memory."""
        self._counts.update(v for v in values if v)
        return self

    def finalize(self) -> "Vocabulary":
        # (-count, value) ordering makes the vocabulary independent of the
        # order the alerts arrived in.
        ordered = sorted(self._counts.items(), key=lambda kv: (-kv[1], kv[0]))
        self.values = tuple(v for v, _ in ordered[: self.max_size])
        self._index = {v: i for i, v in enumerate(self.values)}
        return self

    def fit(self, values: Iterable[str]) -> "Vocabulary":
        return self.partial_fit(values).finalize()

    @property
    def width(self) -> int:
        return len(self.values) + (1 if self.oov_mode == "bucket" else 0)

    def index(self, value: str | None) -> int | None:
        if not value:
            return None
        hit = self._index.get(value)
        if hit is not None:
            return hit
        return len(self.values) if self.oov_mode == "bucket" else None

    def to_dict(self) -> dict:
        return {"name": self.name, "values": list(self.values), "oov_mode": self.oov_mode,
                "max_size": self.max_size}

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocabulary":
        vocab = cls(payload["name"], max_size=payload["max_size"],
                    oov_mode=payload["oov_mode"])
        vocab.values = tuple(payload["values"])
        vocab._index = {v: i for i, v in enumerate(vocab.values)}
        return vocab


class NodeFeatureSchema:
    """Curated categorical + numeric encoding of an alert.

    Segment layout follows Alert-Graph-Embedding/alerts/featurization.py, which
    is already well matched to these two alert schemas, extended with the
    fields that distinguish AMiner alerts.
    """

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self.config.validate()
        self.name_vocab = Vocabulary("name", max_size=self.config.name_vocab_max,
                                     oov_mode=self.config.oov_mode)
        self.resource_vocab = Vocabulary("log_resource", max_size=self.config.resource_vocab_max,
                                         oov_mode=self.config.oov_mode)
        self.group_vocab = Vocabulary("rule_group", max_size=self.config.group_vocab_max,
                                      oov_mode=self.config.oov_mode)
        self._segments: tuple[Segment, ...] = ()
        self._dim = 0
        self._sources: list[int] = []
        self.fitted_on: list[str] = []

    # -- fitting ---------------------------------------------------------
    def partial_fit(self, alerts: Sequence[Alert]) -> "NodeFeatureSchema":
        """Accumulate vocabulary counts from one batch of alerts.

        Call repeatedly across datasets, then `finalize()`, to build a single
        schema shared by every scenario -- without which each run produces its
        own incompatible feature space.
        """
        self.name_vocab.partial_fit(a.name for a in alerts)
        self.resource_vocab.partial_fit(r for a in alerts for r in a.log_resources)
        self.group_vocab.partial_fit(g for a in alerts for g in a.rule_groups)
        self._sources.append(len(alerts))
        return self

    def finalize(self) -> "NodeFeatureSchema":
        for vocab in (self.name_vocab, self.resource_vocab, self.group_vocab):
            vocab.finalize()
        self._build_layout()
        return self

    def fit(self, alerts: Sequence[Alert]) -> "NodeFeatureSchema":
        return self.partial_fit(alerts).finalize()

    def _build_layout(self) -> None:
        spec: list[tuple[str, int, str]] = [
            ("ids_type", len(IDS_TYPES), "onehot"),
            ("name", self.name_vocab.width, "onehot"),
            ("log_resource", self.resource_vocab.width, "multihot"),
            ("rule_group", self.group_vocab.width, "multihot"),
            ("http_method", len(HTTP_METHODS) + 1, "onehot"),
            ("http_status_class", 6, "onehot"),
            ("dest_port", len(WELL_KNOWN_PORTS) + 2, "onehot"),
            ("rule_level", 1, "scalar"),
            ("log_firedtimes", 1, "scalar"),
            ("log_frequency", 1, "scalar"),
            ("log_bytes_toserver", 1, "scalar"),
            ("log_bytes_toclient", 1, "scalar"),
            ("log_pkts_toserver", 1, "scalar"),
            ("log_pkts_toclient", 1, "scalar"),
            ("log_http_length", 1, "scalar"),
            ("alert_severity", 1, "scalar"),
            ("log_rawlog_len", 1, "scalar"),
            ("log_lines_count", 1, "scalar"),
            ("log_affected_paths", 1, "scalar"),
            ("log_missing_chars", 1, "scalar"),
            ("n_mitre_tactics", 1, "scalar"),
            ("has_previous_output", 1, "scalar"),
            ("log_n_prop_values", len(PROPERTY_TYPES), "scalar"),
            # Burst merge: all three are 0 for a single-alert node.
            ("log_count", 1, "scalar"),
            ("log_duration", 1, "scalar"),
            ("log_mean_gap", 1, "scalar"),
        ]
        segments: list[Segment] = []
        offset = 0
        for name, width, kind in spec:
            segments.append(Segment(name, offset, width, kind))
            offset += width
        self._segments = tuple(segments)
        self._dim = offset

    # -- encoding --------------------------------------------------------
    @property
    def feature_dim(self) -> int:
        return self._dim

    @property
    def layout(self) -> tuple[Segment, ...]:
        return self._segments

    def _offsets(self) -> dict[str, Segment]:
        return {s.name: s for s in self._segments}

    def encode(self, alert: Alert) -> np.ndarray:
        if not self._segments:
            raise RuntimeError("NodeFeatureSchema.fit must be called before encode")
        vec = np.zeros(self._dim, dtype=np.float32)
        seg = self._offsets()

        if alert.ids_type in IDS_TYPES:
            vec[seg["ids_type"].offset + IDS_TYPES.index(alert.ids_type)] = 1.0

        idx = self.name_vocab.index(alert.name)
        if idx is not None:
            vec[seg["name"].offset + idx] = 1.0
        for resource in alert.log_resources:
            idx = self.resource_vocab.index(resource)
            if idx is not None:
                vec[seg["log_resource"].offset + idx] = 1.0
        for group in alert.rule_groups:
            idx = self.group_vocab.index(group)
            if idx is not None:
                vec[seg["rule_group"].offset + idx] = 1.0

        if alert.http_method:
            method = alert.http_method.upper()
            pos = HTTP_METHODS.index(method) if method in HTTP_METHODS else len(HTTP_METHODS)
            vec[seg["http_method"].offset + pos] = 1.0

        status = alert.http_status
        # 0 = none, 1..5 = 1xx..5xx
        klass = 0 if status is None else min(max(status // 100, 1), 5)
        vec[seg["http_status_class"].offset + klass] = 1.0

        base = seg["dest_port"].offset
        if alert.dest_port <= 0:
            vec[base + len(WELL_KNOWN_PORTS) + 1] = 1.0  # "none"
        elif alert.dest_port in WELL_KNOWN_PORTS:
            vec[base + WELL_KNOWN_PORTS.index(alert.dest_port)] = 1.0
        else:
            vec[base + len(WELL_KNOWN_PORTS)] = 1.0  # "other"

        scalars = {
            "rule_level": min(alert.rule_level / 15.0, 1.0),
            "log_firedtimes": math.log1p(max(alert.rule_firedtimes, 0)),
            "log_frequency": math.log1p(max(alert.rule_frequency, 0)),
            "log_bytes_toserver": math.log1p(max(alert.bytes_toserver, 0)),
            "log_bytes_toclient": math.log1p(max(alert.bytes_toclient, 0)),
            "log_pkts_toserver": math.log1p(max(alert.pkts_toserver, 0)),
            "log_pkts_toclient": math.log1p(max(alert.pkts_toclient, 0)),
            "log_http_length": math.log1p(max(alert.http_length, 0)),
            "alert_severity": min(alert.alert_severity / 4.0, 1.0),
            "log_rawlog_len": math.log1p(sum(len(r) for r in alert.raw_logs)),
            "log_lines_count": math.log1p(max(alert.log_lines_count, 0)),
            "log_affected_paths": math.log1p(max(alert.n_affected_paths, 0)),
            "log_missing_chars": math.log1p(max(alert.n_missing_chars, 0)),
            "n_mitre_tactics": math.log1p(len(alert.mitre_tactics)),
            "has_previous_output": float(alert.has_previous_output),
        }
        for name, value in scalars.items():
            vec[seg[name].offset] = value

        base = seg["log_n_prop_values"].offset
        for i, ptype in enumerate(PROPERTY_TYPES):
            vec[base + i] = math.log1p(len(alert.props.get(ptype, ())))

        repeats = getattr(alert, "count", 1) - 1
        if repeats > 0:
            duration = max(alert.last_ts - alert.first_ts, 0.0)
            vec[seg["log_count"].offset] = math.log1p(repeats)
            vec[seg["log_duration"].offset] = math.log1p(duration)
            vec[seg["log_mean_gap"].offset] = math.log1p(duration / repeats)
        return vec

    def describe(self) -> list[dict]:
        return [{"name": s.name, "offset": s.offset, "width": s.width, "kind": s.kind}
                for s in self._segments]

    def to_dict(self) -> dict:
        return {
            "format": "alertgraph-node-schema",
            "version": 1,
            "feature_dim": self._dim,
            "fitted_on": list(self.fitted_on),
            "n_alerts_fitted": sum(self._sources),
            "config": {
                "name_vocab_max": self.config.name_vocab_max,
                "resource_vocab_max": self.config.resource_vocab_max,
                "group_vocab_max": self.config.group_vocab_max,
                "oov_mode": self.config.oov_mode,
            },
            "layout": self.describe(),
            "vocabularies": {
                v.name: v.to_dict()
                for v in (self.name_vocab, self.resource_vocab, self.group_vocab)
            },
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "NodeFeatureSchema":
        if payload.get("format") != "alertgraph-node-schema":
            raise ValueError("not an alertgraph node schema")
        if payload.get("version") != 1:
            raise ValueError(f"unsupported schema version {payload.get('version')}")
        cfg = payload["config"]
        schema = cls(FeatureConfig(
            name_vocab_max=cfg["name_vocab_max"],
            resource_vocab_max=cfg["resource_vocab_max"],
            group_vocab_max=cfg["group_vocab_max"],
            oov_mode=cfg["oov_mode"],
        ))
        vocabs = payload["vocabularies"]
        schema.name_vocab = Vocabulary.from_dict(vocabs["name"])
        schema.resource_vocab = Vocabulary.from_dict(vocabs["log_resource"])
        schema.group_vocab = Vocabulary.from_dict(vocabs["rule_group"])
        schema.fitted_on = list(payload.get("fitted_on", []))
        schema._sources = [payload.get("n_alerts_fitted", 0)]
        schema._build_layout()
        if schema.feature_dim != payload["feature_dim"]:
            raise ValueError(
                f"schema rebuilt to {schema.feature_dim} dims, file says {payload['feature_dim']}"
            )
        return schema

    @property
    def fingerprint(self) -> str:
        """Short digest of the layout and vocabularies.

        Two runs whose node vectors live in the same feature space share a
        fingerprint; two that do not, do not. Recorded in every report and
        every saved pickle so a mismatch is detectable rather than silent.
        """
        import hashlib

        payload = self.to_dict()
        payload.pop("fitted_on", None)
        payload.pop("n_alerts_fitted", None)
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def save(self, path) -> "Path":
        from pathlib import Path as _Path

        path = _Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "NodeFeatureSchema":
        from pathlib import Path as _Path

        return cls.from_dict(json.loads(_Path(path).read_text(encoding="utf-8")))


def edge_layout() -> tuple[Segment, ...]:
    return (
        Segment("matched_types", 0, len(PROPERTY_TYPES), "multihot"),
        Segment("ip_origins", len(PROPERTY_TYPES), len(IP_ORIGIN_ORDER), "multihot"),
        Segment("log1p_dt", len(PROPERTY_TYPES) + len(IP_ORIGIN_ORDER), 1, "scalar"),
        Segment("log1p_n_shared_values", len(PROPERTY_TYPES) + len(IP_ORIGIN_ORDER) + 1, 1, "scalar"),
    )


def encode_edge(data: dict) -> np.ndarray:
    """Edge vector. Always `EDGE_DIM` wide, regardless of the active preset, so
    edge tensors from different presets stay directly comparable."""
    vec = np.zeros(EDGE_DIM, dtype=np.float32)
    for ptype in data.get("matched_types", ()):
        if ptype in PROPERTY_TYPES:
            vec[PROPERTY_TYPES.index(ptype)] = 1.0
    base = len(PROPERTY_TYPES)
    for origin in data.get("ip_origins", ()):
        if origin in IP_ORIGIN_ORDER:
            vec[base + IP_ORIGIN_ORDER.index(origin)] = 1.0
    base += len(IP_ORIGIN_ORDER)
    vec[base] = math.log1p(max(float(data.get("dt", 0.0)), 0.0))
    vec[base + 1] = math.log1p(max(int(data.get("n_shared_values", 0)), 0))
    return vec


def vectorise_graphs(
    graphs: Sequence[nx.DiGraph], alerts: Sequence[Alert], schema: NodeFeatureSchema,
    *, progress=None, label: str = "vectorising"
) -> None:
    """Attach `x` to every node and `edge_attr` to every edge, in place."""
    by_uid = {a.uid: a for a in alerts}
    task = progress.task(label, len(graphs)) if progress else None
    for graph in graphs:
        if task is not None:
            task.update()
        for _, data in graph.nodes(data=True):
            alert = by_uid[data["alert_uid"]]
            data["x"] = schema.encode(alert)
        for _, _, data in graph.edges(data=True):
            data["edge_attr"] = encode_edge(data)
        graph.graph["node_dim"] = schema.feature_dim
        graph.graph["edge_dim"] = EDGE_DIM
    if task is not None:
        task.close()
