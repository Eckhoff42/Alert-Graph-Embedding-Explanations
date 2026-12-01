"""Configuration objects and property presets for alert graph construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Literal

# Canonical order of timeline-defining property types. The edge vector's
# multi-hot block always uses this order and this width, so edge tensors from
# different presets stay directly comparable.
PROPERTY_TYPES: tuple[str, ...] = (
    "ip",
    "domain",
    "host",
    "user",
    "product_correlation_id",
    "email",
)

PROPERTY_PRESETS: dict[str, frozenset[str]] = {
    "minimal": frozenset({"ip", "user"}),
    "full": frozenset(PROPERTY_TYPES),
    # Every type that adds structure without bridging unrelated graphs: host
    # and email mostly duplicate ip/user links.
    "linked4": frozenset({"ip", "user", "product_correlation_id", "domain"}),
}

# Presets built when none are requested.
DEFAULT_PRESETS: tuple[str, ...] = ("minimal", "full")

IP_ORIGINS: tuple[str, ...] = ("agent", "src_dest")

OversizePolicy = Literal["drop", "split", "keep"]


@dataclass(frozen=True, slots=True)
class PropertyConfig:
    """Controls how timeline-defining properties are pulled out of an alert."""

    ip_origins: frozenset[str] = frozenset(IP_ORIGINS)
    # Keep the origin in the frontier key, so "this IP as a Wazuh agent" and
    # "this IP as a Suricata src_ip" are separate timelines. Setting this False
    # merges them, which links sensor-host activity to network activity but
    # makes the 10 agent IPs much stronger hubs.
    ip_origin_in_key: bool = True
    drop_special_ips: bool = True
    ip_blocklist: frozenset[str] = frozenset()
    # Empty by default: wpscan.com / nmap.org come from scanner User-Agent
    # strings and are genuine attacker pivots, not junk.
    domain_blocklist: frozenset[str] = frozenset()
    include_email_domains: bool = True
    # Cap per-field regex scanning; some URLs in this corpus are long base64.
    max_scan_chars: int = 4096

    def validate(self) -> None:
        unknown = self.ip_origins - set(IP_ORIGINS)
        if unknown:
            raise ValueError(f"unknown ip origins: {sorted(unknown)}")
        if not self.ip_origins:
            raise ValueError("ip_origins must not be empty")
        if self.max_scan_chars < 1:
            raise ValueError("max_scan_chars must be >= 1")


@dataclass(frozen=True, slots=True)
class AlertGraphConfig:
    """Controls the frontier build and the component size filter."""

    property_types: frozenset[str] = PROPERTY_PRESETS["minimal"]
    time_cutoff: float = 30.0
    min_size: int = 2
    max_size: int = 200
    oversize_policy: OversizePolicy = "drop"
    # A (property_type, value) held by more than this share of all alerts
    # links nothing -- not this scenario's attacker, but its sensor. Left at
    # 1.0, no key is ever frequent enough to hit the cap. See
    # `builder.hub_keys`.
    max_key_share: float = 1.0
    # Collapse repeats (same rule name + same linking keys, each at most
    # `burst_gap` s after the previous one) into one node before linking.
    burst_merge: bool = False
    burst_gap: float = 10.0
    properties: PropertyConfig = field(default_factory=PropertyConfig)

    def validate(self) -> None:
        unknown = self.property_types - set(PROPERTY_TYPES)
        if unknown:
            raise ValueError(f"unknown property types: {sorted(unknown)}")
        if not self.property_types:
            raise ValueError("property_types must not be empty")
        if self.time_cutoff < 0:
            raise ValueError("time_cutoff must be >= 0")
        if self.min_size < 1:
            raise ValueError("min_size must be >= 1")
        if self.max_size < self.min_size:
            raise ValueError("max_size must be >= min_size")
        if self.oversize_policy not in ("drop", "split", "keep"):
            raise ValueError(f"bad oversize_policy: {self.oversize_policy!r}")
        if not (0.0 < self.max_key_share <= 1.0):
            raise ValueError("max_key_share must be in (0, 1]")
        if self.burst_gap < 0:
            raise ValueError("burst_gap must be >= 0")
        self.properties.validate()

    def preset_label(self) -> str:
        """The preset name if these property types match one, else a joined list."""
        for name, types in PROPERTY_PRESETS.items():
            if types == self.property_types:
                return name
        return "+".join(sorted(self.property_types))

    def with_preset(self, preset: str) -> "AlertGraphConfig":
        if preset not in PROPERTY_PRESETS:
            raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PROPERTY_PRESETS)}")
        return replace(self, property_types=PROPERTY_PRESETS[preset])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["property_types"] = sorted(self.property_types)
        d["properties"]["ip_origins"] = sorted(self.properties.ip_origins)
        d["properties"]["ip_blocklist"] = sorted(self.properties.ip_blocklist)
        d["properties"]["domain_blocklist"] = sorted(self.properties.domain_blocklist)
        return d


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Controls node-vector vocabulary fitting."""

    name_vocab_max: int = 128
    resource_vocab_max: int = 64
    group_vocab_max: int = 64
    oov_mode: Literal["bucket", "zero"] = "bucket"

    def validate(self) -> None:
        if self.oov_mode not in ("bucket", "zero"):
            raise ValueError(f"bad oov_mode: {self.oov_mode!r}")
        for n in (self.name_vocab_max, self.resource_vocab_max, self.group_vocab_max):
            if n < 1:
                raise ValueError("vocabulary caps must be >= 1")
