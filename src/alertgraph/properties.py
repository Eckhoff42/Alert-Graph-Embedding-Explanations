"""Extraction of the six timeline-defining properties from a normalised alert.

Design principle: prefer context-anchored extraction (a named field, or a regex
anchored on a known log grammar) over free-text scanning. Free-text scanning is
a fallback, because a naive FQDN sweep over this corpus returns `timthumb.php`
(2,934 hits) and the username `shane.watson` (2,616) as "domains".
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable

from .config import PROPERTY_TYPES, PropertyConfig
from .parsing import Alert
from .patterns import (
    DNSMASQ_QUERY_RE,
    DOMAIN_NOISE,
    EMAIL_LOCAL_BLOCK_RE,
    EMAIL_RE,
    EXT_BLOCKLIST,
    FQDN_RE,
    HOST_BLOCKLIST,
    IPV4_RE,
    PCID_BLOCKLIST,
    PCID_PATTERNS,
    PROGRAM_TOKEN_RE,
    SU_RE,
    SYSLOG_HOST_RE,
    TLD_ALLOWLIST,
    URL_HOST_RE,
    USER_BLOCKLIST,
    USER_PATTERNS,
)


def clean_ip(value: str | None) -> str | None:
    """Normalise an IP field, stripping a trailing `:port`.

    `data.dstip` carries `"ip:port"` in 9,186 of its 9,282 occurrences. The
    split is guarded on there being exactly one colon so IPv6 is never mangled.
    """
    if not value:
        return None
    text = value.strip()
    if text.count(":") == 1:
        left, right = text.rsplit(":", 1)
        if right.isdigit():
            text = left
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return None
    return text


def is_routable_ip(value: str, cfg: PropertyConfig) -> bool:
    """Private ranges are kept -- the whole lab network is RFC1918."""
    if value in cfg.ip_blocklist:
        return False
    if not cfg.drop_special_ips:
        return True
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (
        addr.is_unspecified
        or addr.is_loopback
        or addr.is_multicast
        or addr.is_link_local
        or addr.is_reserved
    )


def normalize_domain(value: str | None, cfg: PropertyConfig) -> str | None:
    if not value:
        return None
    text = value.strip().rstrip(".").lower()
    if not text or len(text) > 253 or "." not in text:
        return None
    try:  # an IPv4 literal is an IP, not a domain
        ipaddress.ip_address(text)
        return None
    except ValueError:
        pass
    last = text.rsplit(".", 1)[-1]
    if last in EXT_BLOCKLIST or last not in TLD_ALLOWLIST:
        return None
    if text in DOMAIN_NOISE or text in cfg.domain_blocklist:
        return None
    return text


def normalize_host(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().rstrip(".").lower()
    if not text or len(text) > 253 or text in HOST_BLOCKLIST:
        return None
    if PROGRAM_TOKEN_RE.match(text):
        return None
    try:  # an IP is an IP, not a hostname
        ipaddress.ip_address(text)
        return None
    except ValueError:
        pass
    return text


def normalize_user(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().strip("<>").strip('"').lower()
    if not text or len(text) > 64 or text in USER_BLOCKLIST:
        return None
    if "@" in text or "=" in text or any(c.isspace() for c in text):
        return None
    if text.isdigit():
        return None
    return text


def syslog_host(line: str) -> str | None:
    match = SYSLOG_HOST_RE.match(line)
    return normalize_host(match.group("host")) if match else None


def _texts(alert: Alert, cfg: PropertyConfig) -> list[str]:
    """Every free-text blob worth scanning, each capped to avoid pathological
    regex work on the long base64 URLs in this corpus."""
    cap = cfg.max_scan_chars
    return [t[:cap] for t in (*alert.raw_logs, *alert.extra_text) if t]


def extract_ips(alert: Alert, cfg: PropertyConfig) -> dict[str, set[str]]:
    """Returns {ip: {origins}}.

    AMiner alerts carry no structured IP field beyond `AMiner.ID`, so the
    free-text sweep is what gives them real linking power: with it, 4,897 of
    the 4,913 test alerts carry at least one IP.
    """
    found: dict[str, set[str]] = {}

    def add(raw: str | None, origin: str) -> None:
        ip = clean_ip(raw)
        if ip and is_routable_ip(ip, cfg):
            found.setdefault(ip, set()).add(origin)

    add(alert.fields.get("agent_ip"), "agent")
    for raw in alert.fields.get("ips") or ():
        add(raw, "src_dest")
    for text in _texts(alert, cfg):
        for match in IPV4_RE.findall(text):
            add(match, "src_dest")
    return found


def extract_domains(alert: Alert, cfg: PropertyConfig) -> set[str]:
    out: set[str] = set()

    def add(raw: str | None) -> None:
        domain = normalize_domain(raw, cfg)
        if domain:
            out.add(domain)

    add(alert.fields.get("http_hostname"))
    add(alert.fields.get("sni"))
    for key in ("url", "redirect"):
        raw = alert.fields.get(key)
        if raw:
            for host in URL_HOST_RE.findall(raw):
                add(host)
    for text in _texts(alert, cfg):
        match = DNSMASQ_QUERY_RE.search(text)
        if match:
            add(match.group("name"))
        for candidate in FQDN_RE.findall(text):
            add(candidate)
    if cfg.include_email_domains:
        for email in extract_emails(alert, cfg):
            add(email.split("@", 1)[1])
    return out


def extract_hosts(alert: Alert, cfg: PropertyConfig) -> set[str]:
    out: set[str] = set()
    host = normalize_host(alert.fields.get("hostname"))
    if host:
        out.add(host)
    # A bare label in data.http.hostname is a host; a dotted one is a domain.
    http_host = alert.fields.get("http_hostname")
    if http_host and "." not in http_host:
        host = normalize_host(http_host)
        if host:
            out.add(host)
    for text in _texts(alert, cfg):
        host = syslog_host(text)
        if host:
            out.add(host)
    return out


def extract_users(alert: Alert, cfg: PropertyConfig) -> set[str]:
    out: set[str] = set()
    for raw in alert.fields.get("users") or ():
        user = normalize_user(raw)
        if user:
            out.add(user)
    for text in _texts(alert, cfg):
        for pattern in USER_PATTERNS:
            for match in pattern.findall(text):
                user = normalize_user(match)
                if user:
                    out.add(user)
        for left, right in SU_RE.findall(text):
            for candidate in (left, right):
                user = normalize_user(candidate)
                if user:
                    out.add(user)
    return out


def extract_correlation_ids(alert: Alert, cfg: PropertyConfig) -> set[str]:
    """Namespaced by kind, so a flow id can never collide with a session id."""
    out: set[str] = set()
    flow_id = alert.fields.get("flow_id")
    if flow_id and flow_id not in PCID_BLOCKLIST:
        out.add(f"flow:{flow_id}")
    for text in _texts(alert, cfg):
        for kind, pattern in PCID_PATTERNS:
            for match in pattern.findall(text):
                value = match.strip()
                if value and value not in PCID_BLOCKLIST:
                    out.add(f"{kind}:{value}")
    return out


def extract_emails(alert: Alert, cfg: PropertyConfig) -> set[str]:
    out: set[str] = set()
    for text in _texts(alert, cfg):
        for local, domain in EMAIL_RE.findall(text):
            if EMAIL_LOCAL_BLOCK_RE.search(local):
                continue
            if not normalize_domain(domain, cfg):
                continue
            address = f"{local}@{domain}".lower()
            if len(address) <= 254:
                out.add(address)
    return out


def extract_properties(alert: Alert, cfg: PropertyConfig) -> None:
    """Populate `alert.props` and `alert.ip_origins` for ALL six types.

    Extraction is preset-independent on purpose: presets are applied as a
    filter inside the builder, so node vectors and property statistics are
    identical no matter which preset is being built.
    """
    ip_origins = extract_ips(alert, cfg)
    alert.ip_origins = {ip: frozenset(origins) for ip, origins in ip_origins.items()}
    alert.props = {
        "ip": frozenset(ip_origins),
        "domain": frozenset(extract_domains(alert, cfg)),
        "host": frozenset(extract_hosts(alert, cfg)),
        "user": frozenset(extract_users(alert, cfg)),
        "product_correlation_id": frozenset(extract_correlation_ids(alert, cfg)),
        "email": frozenset(extract_emails(alert, cfg)),
    }


def extract_all(alerts: Iterable[Alert], cfg: PropertyConfig, *, progress=None) -> None:
    total = len(alerts) if hasattr(alerts, "__len__") else None
    task = progress.task("extracting properties", total) if progress else None
    try:
        for alert in alerts:
            extract_properties(alert, cfg)
            if task is not None:
                task.update()
    finally:
        if task is not None:
            task.close()


def frontier_keys(alert: Alert, ptype: str, cfg: PropertyConfig) -> list[str]:
    """The frontier keys this alert contributes for one property type.

    IP keys optionally carry their origin, keeping "this IP as a sensor host"
    and "this IP as a network endpoint" on separate timelines.
    """
    values = alert.props.get(ptype, frozenset())
    if ptype != "ip":
        return sorted(values)
    keys: list[str] = []
    for ip in sorted(values):
        origins = alert.ip_origins.get(ip, frozenset()) & cfg.ip_origins
        if not origins:
            continue
        if cfg.ip_origin_in_key:
            keys.extend(f"{ip}|{origin}" for origin in sorted(origins))
        else:
            keys.append(ip)
    return keys


def key_value(ptype: str, key: str) -> str:
    """Strip the origin suffix from an IP frontier key."""
    return key.split("|", 1)[0] if ptype == "ip" else key


def key_origins(ptype: str, key: str) -> frozenset[str]:
    if ptype != "ip" or "|" not in key:
        return frozenset()
    return frozenset({key.split("|", 1)[1]})


__all__ = [
    "PROPERTY_TYPES",
    "clean_ip",
    "extract_all",
    "extract_properties",
    "frontier_keys",
    "is_routable_ip",
    "key_origins",
    "key_value",
    "normalize_domain",
    "normalize_host",
    "normalize_user",
    "syslog_host",
]
