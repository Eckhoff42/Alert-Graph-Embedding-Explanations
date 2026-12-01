"""Run-directory naming, so repeated builds stay distinguishable.

Names lead with a sortable timestamp, so a plain `ls` lists runs in the order
they happened (newest last; `ls -r` or `ls -t` puts newest first).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .config import DEFAULT_PRESETS, IP_ORIGINS, AlertGraphConfig

_SAFE = re.compile(r"[^A-Za-z0-9._+-]+")
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"


def _slug(text: str) -> str:
    return _SAFE.sub("-", text).strip("-")


def _num(value: float) -> str:
    """30.0 -> '30', 7.5 -> '7.5'."""
    return str(int(value)) if float(value).is_integer() else str(value)


def config_slug(config: AlertGraphConfig, presets: Sequence[str]) -> str:
    """The settings worth seeing in a directory name.

    Only knobs that differ from the defaults are appended, so an ordinary run
    stays short.
    """
    props = config.properties
    parts = [
        f"dt{_num(config.time_cutoff)}",
        f"sz{config.min_size}-{config.max_size}",
        _slug(config.oversize_policy),
    ]
    if config.burst_merge:
        parts.append(f"burst{_num(config.burst_gap)}")
    if set(presets) != set(DEFAULT_PRESETS):
        parts.append("p-" + "+".join(_slug(p) for p in presets))
    if props.ip_origins != frozenset(IP_ORIGINS):
        parts.append("ip-" + "+".join(sorted(props.ip_origins)))
    if not props.ip_origin_in_key:
        parts.append("mergeip")
    if props.ip_blocklist:
        parts.append(f"ipblock{len(props.ip_blocklist)}")
    if props.domain_blocklist:
        parts.append(f"domblock{len(props.domain_blocklist)}")
    return "_".join(parts)


def default_run_name(
    dataset: str | Path,
    config: AlertGraphConfig,
    presets: Sequence[str],
    *,
    now: datetime | None = None,
) -> str:
    """`<timestamp>__<dataset>__<settings>`, e.g.

    `20260916-141659__russellmitchell.combined__dt30_sz2-200_drop`
    """
    stamp = (now or datetime.now()).strftime(TIMESTAMP_FORMAT)
    return f"{stamp}__{_slug(Path(dataset).stem)}__{config_slug(config, presets)}"


def run_timestamp(name: str) -> datetime | None:
    """Recover the run time from a directory name, if it carries one."""
    head = name.split("__", 1)[0]
    try:
        return datetime.strptime(head, TIMESTAMP_FORMAT)
    except ValueError:
        return None


def resolve_run_dir(
    root: str | Path,
    dataset: str | Path,
    config: AlertGraphConfig,
    presets: Sequence[str],
    *,
    run_name: str | None = None,
    now: datetime | None = None,
) -> Path:
    name = _slug(run_name) if run_name else default_run_name(dataset, config, presets, now=now)
    return Path(root) / name
