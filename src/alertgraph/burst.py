"""Burst merge: collapse runs of near-identical alerts into one node.

Scanners (dirb, wpscan, ...) fire thousands of alerts with the same rule name
from the same IP within seconds. Under the frontier rule each repeat becomes a
node, the component outgrows `max_size` and is dropped whole. Merging the
repeats first keeps the attack while still recording how big it was.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .builder import graph_label
from .config import PROPERTY_TYPES, AlertGraphConfig
from .parsing import Alert
from .properties import frontier_keys

# Per-alert counters folded into the burst: volumes add up, levels take the max.
SUMMED = ("bytes_toserver", "bytes_toclient", "pkts_toserver", "pkts_toclient",
          "http_length", "log_lines_count", "n_affected_paths", "n_missing_chars")
MAXED = ("rule_level", "rule_firedtimes", "rule_frequency", "alert_severity")


class Burst:
    """A run of alerts sharing a rule name and linking keys.

    Duck-types `Alert` for the builder and the node vectoriser: anything not
    aggregated here (props, name, raw_logs, ...) is read from the first alert,
    which by construction has the same name and linking keys as the rest.
    `timestamp` is the first timestamp so bursts sort like alerts; the builder
    measures dt against `last_ts`.
    """

    is_burst = True

    def __init__(self, alert: Alert) -> None:
        self.rep = alert
        self.uid = alert.uid
        self.idx = alert.idx
        self.timestamp = self.first_ts = self.last_ts = alert.timestamp
        self.count = 1
        self.members: list[str] = [alert.uid]
        self.label_counts: Counter = Counter({alert.label: 1})
        for name in SUMMED + MAXED:
            setattr(self, name, getattr(alert, name))

    def add(self, alert: Alert) -> None:
        self.last_ts = alert.timestamp
        self.count += 1
        self.members.append(alert.uid)
        self.label_counts[alert.label] += 1
        for name in SUMMED:
            setattr(self, name, getattr(self, name) + getattr(alert, name))
        for name in MAXED:
            setattr(self, name, max(getattr(self, name), getattr(alert, name)))

    @property
    def label(self) -> str:
        return graph_label(self.label_counts)

    @property
    def duration(self) -> float:
        return self.last_ts - self.first_ts

    def __getattr__(self, name: str):
        # Only reached for attributes not set above; guard `rep` itself so a
        # half-built instance (e.g. during unpickling) cannot recurse.
        if name == "rep":
            raise AttributeError(name)
        return getattr(self.rep, name)


def merge_bursts(alerts: Sequence[Alert], config: AlertGraphConfig, *, gap: float) -> list[Burst]:
    """Merge chronologically sorted alerts into bursts, in first-timestamp order.

    Signature = (rule name, sorted linking keys over the enabled property
    types). One burst per signature is open at a time; an alert joins it when
    it is at most `gap` seconds after the burst's current `last_ts`, otherwise
    it opens a new one.
    """
    enabled = [t for t in PROPERTY_TYPES if t in config.property_types]
    out: list[Burst] = []
    open_: dict[tuple, Burst] = {}
    for alert in alerts:
        keys = tuple(sorted((t, k) for t in enabled
                            for k in frontier_keys(alert, t, config.properties)))
        sig = (alert.name, keys)
        burst = open_.get(sig)
        if burst is not None and alert.timestamp - burst.last_ts <= gap:
            burst.add(alert)
            continue
        burst = Burst(alert)
        open_[sig] = burst
        out.append(burst)
    # Already in first-timestamp order for sorted input; the stable sort makes
    # that hold for any input order too.
    out.sort(key=lambda b: b.first_ts)
    return out
