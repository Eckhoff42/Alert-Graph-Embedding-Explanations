"""Regexes and word lists for property extraction.

Every pattern and list here was tuned against the russellmitchell scenario of
the AIT Alert Data Set; the comments record the observed counts that justify
each entry.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------
# IP addresses
# --------------------------------------------------------------------------
# Strict octets plus boundary guards, so version strings ("john-1.7.6-jumbo",
# "v0.1.tar.gz") do not match while payload paths
# ("/dev/tcp/192.168.230.122/47124") still do.
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4_RE = re.compile(rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w.])")

# --------------------------------------------------------------------------
# Syslog
# --------------------------------------------------------------------------
# The trailing "program token followed by a colon" is load bearing. dnsmasq
# lines are hostless -- "Jan 21 00:00:09 dnsmasq[3326]: query[A] ..." -- and
# without this guard the program name would be captured as a hostname on ~96
# alerts, cross-linking unrelated DNS events.
SYSLOG_HOST_RE = re.compile(
    r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+"
    r"\d{2}:\d{2}:\d{2}\s+"
    r"(?P<host>[A-Za-z0-9][A-Za-z0-9._-]*)\s+"
    r"(?P<prog>[A-Za-z0-9_./-]+)(?:\[\d+\])?:"
)

# "Jan 24 03:56:53 dnsmasq[15084]: query[TXT] version.bind from 192.168.230.122"
DNSMASQ_QUERY_RE = re.compile(
    r"query\[(?P<qtype>[A-Z]+)\]\s+(?P<name>\S+)\s+from\s+(?P<ip>\S+)"
)

# --------------------------------------------------------------------------
# Domains
# --------------------------------------------------------------------------
URL_HOST_RE = re.compile(r"https?://([A-Za-z0-9.-]+)")

FQDN_RE = re.compile(
    r"(?<![\w.-])"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.){1,8}"
    r"[A-Za-z]{2,24}"
    r"(?![\w-])"
)

# Curated against the corpus. "custom" is the dnsteal exfiltration suffix in
# this scenario; "local"/"lan"/"internal" are the lab's internal suffixes.
TLD_ALLOWLIST: frozenset[str] = frozenset(
    """
    com org net edu gov mil int info biz io ai co dev app cloud online site xyz
    at de fr uk nl se no dk fi ru cn jp eu it es pl ch be cz us ca au in br me tv cc
    local lan internal custom
    """.split()
)

# Last-label rejects. Every entry below was observed as an FQDN false positive:
# timthumb.php (2,934), dump.sql, screen.css, system.cpu, version.bind, ...
EXT_BLOCKLIST: frozenset[str] = frozenset(
    """
    php html htm css js json xml txt log sql sh py pl rb asp aspx jsp cgi phtml inc
    png jpg jpeg gif svg ico woff woff2 ttf pdf zip gz tar bz2 exe dll bin
    conf cfg ini yml yaml bak tmp swp map csv xls xlsx doc docx jar war class
    old orig save sample dist lock pid sock service socket target timer mount
    cpu mem bind version dat db sqlite md
    """.split()
)

# Always dropped, regardless of the user-configurable domain blocklist.
DOMAIN_NOISE: frozenset[str] = frozenset(
    {"localhost", "localhost.localdomain", "config.local", "version.bind", "system.cpu"}
)

# --------------------------------------------------------------------------
# Hosts
# --------------------------------------------------------------------------
# agent.name is the constant "wazuh-client" across all 41,488 Wazuh alerts;
# admitting it as a host would collapse the whole corpus into one component.
HOST_BLOCKLIST: frozenset[str] = frozenset(
    {"localhost", "-", "?", "unknown", "none", "null", "wazuh-client", "wazuh.manager"}
)
PROGRAM_TOKEN_RE = re.compile(r"^[\w.-]+\[\d+\]:?$")

# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------
USER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\buser=<?([A-Za-z0-9._-]{1,64})>?"),          # dovecot, ~14.6k hits
    re.compile(r"\bfor user ([A-Za-z0-9._-]{1,64})"),
    re.compile(r"\bAccepted \S+ for ([A-Za-z0-9._-]{1,64}) from"),
    re.compile(r"\b(?:Failed password for|Invalid user)\s+(?:invalid user\s+)?([A-Za-z0-9._-]{1,64})"),
    re.compile(r"\bacct=\"([^\"]{1,64})\""),                    # auditd
    re.compile(r"\bUSER=([A-Za-z0-9._-]{1,64})"),
)

# Captures BOTH sides of a privilege escalation: "Successful su for jhall by
# www-data" yields {jhall, www-data}, which is what makes an escalation graph
# coherent.
SU_RE = re.compile(r"su for ([A-Za-z0-9._-]{1,64}) by ([A-Za-z0-9._-]{1,64})")

USER_BLOCKLIST: frozenset[str] = frozenset(
    {"", "-", "?", "unknown", "(unknown)", "none", "null", "n/a"}
)

# --------------------------------------------------------------------------
# Product correlation ids
# --------------------------------------------------------------------------
# Values are namespaced by kind ("flow:123" vs "imapsession:123") so ids from
# different products can never collide.
#
# Measured coverage on the full file (45,544 alerts):
#   imapsession 14,605 alerts / 4,864 distinct   <- by far the most useful
#   flow         9,186 alerts / 2,432 distinct
#   audit          131 alerts /   114 distinct
#   eximqueue        1 alert
#
# Deliberately excluded: data.tx_id (constant "0"), data.alert.signature_id and
# the fast.log [1:2024364:4] triple (rule identities, not correlation ids), and
# data.id (it is the HTTP status code on 4,465 web-accesslog alerts).
PCID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("imapsession", re.compile(r"\bsession=<([A-Za-z0-9+/=]{4,64})>")),
    ("audit", re.compile(r"\bmsg=audit\((\d+\.\d+:\d+)\)")),
    ("eximqueue", re.compile(r"\bid=([A-Za-z0-9]{6}-[A-Za-z0-9]{6}-[A-Za-z0-9]{2})\b")),
)
PCID_BLOCKLIST: frozenset[str] = frozenset({"", "0", "-", "none", "null", "0.000000"})

# --------------------------------------------------------------------------
# Email
# --------------------------------------------------------------------------
EMAIL_RE = re.compile(
    r"(?<![\w.+-])"
    r"([A-Za-z0-9._%+-]{1,64})@"
    r"([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+)"
    r"(?![\w-])"
)
# Rejects the one real false positive in the corpus: the Horde Message-ID
# "20220121064216.Horde.fY9qCdOnFp0t7w1V1DkSfM5@mail.dmz.smith...".
EMAIL_LOCAL_BLOCK_RE = re.compile(r"^\d{8,}\.|\.Horde\.")

# --------------------------------------------------------------------------
# Node feature vocabularies
# --------------------------------------------------------------------------
IDS_TYPES: tuple[str, ...] = (
    "aminer",
    "suricata",
    "apache",
    "dovecot",
    "sshd",
    "dnsmasq",
    "exim4",
    "syslog",
    "other_wazuh",
)

WELL_KNOWN_PORTS: tuple[int, ...] = (22, 25, 53, 80, 110, 143, 443, 587, 8080)

HTTP_METHODS: tuple[str, ...] = (
    "GET", "POST", "HEAD", "PUT", "DELETE", "OPTIONS", "PATCH", "TRACE", "CONNECT",
)

# Maps a log-file path fragment onto an ids_type. The same map serves Wazuh
# (via `location`) and AMiner (via LogData.LogResources), which is what puts
# the two sources into one feature space.
LOG_PATH_IDS_TYPES: tuple[tuple[str, str], ...] = (
    ("suricata", "suricata"),
    ("apache2", "apache"),
    ("auth.log", "sshd"),
    ("dnsmasq", "dnsmasq"),
    ("exim4", "exim4"),
    ("mail.log", "exim4"),
    ("mail.info", "exim4"),
    ("dovecot", "dovecot"),
    ("syslog", "syslog"),
)
