import pytest

from alertgraph.config import PROPERTY_TYPES, PropertyConfig
from alertgraph.properties import (
    clean_ip,
    frontier_keys,
    normalize_domain,
    normalize_host,
    normalize_user,
    syslog_host,
)
from tests.synthetic import aminer, to_alerts, wazuh

CFG = PropertyConfig()


def props(record, ptype):
    alert = to_alerts([record])[0]
    return set(alert.props[ptype])


# --- ip -------------------------------------------------------------------
def test_ip_origins_tagged():
    alert = to_alerts([wazuh(1.0, agent_ip="10.0.0.1", srcip="10.0.0.2")])[0]
    assert alert.ip_origins["10.0.0.1"] == frozenset({"agent"})
    assert alert.ip_origins["10.0.0.2"] == frozenset({"src_dest"})


def test_dstip_with_port_is_split():
    """data.dstip carries "ip:port" in 9,186 of its 9,282 occurrences."""
    assert clean_ip("192.168.230.4:55986") == "192.168.230.4"
    assert "192.168.230.4" in props(wazuh(1.0, dstip="192.168.230.4:55986"), "ip")


def test_ipv6_not_split_on_colon():
    assert clean_ip("fe80::1") == "fe80::1"


@pytest.mark.parametrize("ip", ["0.0.0.0", "127.0.0.1", "224.0.0.1", "169.254.1.1"])
def test_special_ips_dropped(ip):
    assert ip not in props(wazuh(1.0, agent_ip="10.0.0.1", srcip=ip), "ip")


def test_private_ips_kept():
    assert "192.168.1.1" in props(wazuh(1.0, srcip="192.168.1.1"), "ip")


def test_ip_regex_rejects_version_strings():
    assert props(wazuh(1.0, agent_ip="10.0.0.1", full_log="john-1.7.6-jumbo v0.1.tar.gz"),
                 "ip") == {"10.0.0.1"}


def test_ip_found_in_payload_path():
    found = props(wazuh(1.0, agent_ip="10.0.0.1", full_log="/dev/tcp/192.168.230.122/47124"), "ip")
    assert "192.168.230.122" in found


def test_aminer_ips_from_raw_log_and_id():
    found = props(aminer(1.0, aminer_id="10.0.0.5",
                         raw="Jan 24 03:56:47 h sshd[1]: from 192.168.230.122 port 44004"), "ip")
    assert found == {"10.0.0.5", "192.168.230.122"}


def test_ip_blocklist_and_origin_filter():
    cfg = PropertyConfig(ip_blocklist=frozenset({"10.0.0.1"}))
    alert = to_alerts([wazuh(1.0, agent_ip="10.0.0.1", srcip="10.0.0.2")], cfg)[0]
    assert set(alert.props["ip"]) == {"10.0.0.2"}


def test_frontier_key_carries_origin_by_default():
    alert = to_alerts([wazuh(1.0, agent_ip="10.0.0.1", srcip="10.0.0.2")])[0]
    assert frontier_keys(alert, "ip", CFG) == ["10.0.0.1|agent", "10.0.0.2|src_dest"]
    merged = PropertyConfig(ip_origin_in_key=False)
    assert frontier_keys(alert, "ip", merged) == ["10.0.0.1", "10.0.0.2"]


def test_frontier_key_respects_origin_filter():
    alert = to_alerts([wazuh(1.0, agent_ip="10.0.0.1", srcip="10.0.0.2")])[0]
    cfg = PropertyConfig(ip_origins=frozenset({"src_dest"}))
    assert frontier_keys(alert, "ip", cfg) == ["10.0.0.2|src_dest"]


# --- domain ---------------------------------------------------------------
@pytest.mark.parametrize(
    "junk",
    ["timthumb.php", "thumb.php", "Imap.php", "index.php", "dump.sql", "screen.css",
     "version.bind", "config.local", "system.cpu"],
)
def test_fqdn_rejects_file_extensions_and_noise(junk):
    assert normalize_domain(junk, CFG) is None


@pytest.mark.parametrize("user", ["shane.watson", "andrea.moss", "traci.stevenson"])
def test_fqdn_rejects_usernames(user):
    assert normalize_domain(user, CFG) is None


def test_domain_from_http_hostname_and_sni():
    record = wazuh(1.0, data={"http": {"hostname": "Intranet.Smith.RussellMitchell.com"},
                              "tls": {"sni": "shavar.services.mozilla.com"}})
    assert props(record, "domain") == {
        "intranet.smith.russellmitchell.com", "shavar.services.mozilla.com"}


def test_dnsteal_custom_suffix_is_allowed():
    """dnsteal exfiltrates over names ending in .custom."""
    raw = "Jan 24 03:56:53 dnsmasq[1]: query[TXT] fWjOBun1zAf.custom from 10.0.0.2"
    assert "fwjobun1zaf.custom" in props(aminer(1.0, raw=raw), "domain")


def test_ipv4_literal_is_not_a_domain():
    assert normalize_domain("192.168.1.1", CFG) is None


def test_domain_blocklist_is_configurable():
    cfg = PropertyConfig(domain_blocklist=frozenset({"wpscan.com"}))
    assert normalize_domain("wpscan.com", CFG) == "wpscan.com"  # kept by default
    assert normalize_domain("wpscan.com", cfg) is None


# --- host -----------------------------------------------------------------
def test_syslog_host_extracted():
    assert syslog_host("Jan 24 03:56:47 inet-dns sshd[15085]: Did not receive") == "inet-dns"


def test_hostless_dnsmasq_line_yields_no_host():
    """dnsmasq syslog lines have no hostname field; without the program-token
    guard the program name would be captured as a host."""
    assert syslog_host("Jan 21 00:00:09 dnsmasq[3326]: query[A] x from 1.2.3.4") is None


def test_agent_name_is_never_a_host():
    assert normalize_host("wazuh-client") is None
    assert "wazuh-client" not in props(wazuh(1.0), "host")


def test_ip_is_not_a_host():
    assert normalize_host("10.0.0.1") is None


def test_predecoder_hostname_used():
    record = wazuh(1.0, predecoder={"hostname": "Davey-Mail"})
    assert props(record, "host") == {"davey-mail"}


# --- user -----------------------------------------------------------------
def test_user_from_dovecot_session_line():
    assert "andrea.moss" in props(wazuh(1.0, full_log="imap-login: user=<andrea.moss>, rip=1.2.3.4"),
                                  "user")


def test_su_line_captures_both_sides():
    """The escalation edge is what makes a privilege-escalation graph cohere."""
    found = props(wazuh(1.0, full_log="Successful su for jhall by www-data"), "user")
    assert {"jhall", "www-data"} <= found


def test_user_strips_brackets_and_rejects_junk():
    assert normalize_user("<Alyssa.Hayes>") == "alyssa.hayes"
    assert normalize_user("root") == "root"
    for junk in ("", "-", "unknown", "12345", "a b", "x=y", "a@b.com"):
        assert normalize_user(junk) is None


def test_structured_srcuser_used():
    assert props(wazuh(1.0, data={"srcuser": "<jhall>"}), "user") == {"jhall"}


# --- product_correlation_id ----------------------------------------------
def test_pcid_namespacing_prevents_collision():
    """A flow id and a session id with the same digits must not link."""
    flow = props(wazuh(1.0, data={"flow_id": "123"}), "product_correlation_id")
    session = props(wazuh(1.0, full_log="imap-login: session=<123456>"),
                    "product_correlation_id")
    assert flow == {"flow:123"}
    assert session == {"imapsession:123456"}
    assert flow.isdisjoint(session)


def test_pcid_from_audit_and_exim():
    assert props(wazuh(1.0, full_log="type=USER_ACCT msg=audit(1642.123:456): x"),
                 "product_correlation_id") == {"audit:1642.123:456"}
    assert props(wazuh(1.0, full_log="2022-01-24 exim id=1nBvLS-0002qZ-9X <= x"),
                 "product_correlation_id") == {"eximqueue:1nBvLS-0002qZ-9X"}


def test_pcid_blocklist_drops_zero():
    assert props(wazuh(1.0, data={"flow_id": "0"}), "product_correlation_id") == set()


# --- email ----------------------------------------------------------------
def test_email_extracted_and_lowercased():
    assert props(wazuh(1.0, full_log="to=<Alyssa.Hayes@smith.russellmitchell.com>"),
                 "email") == {"alyssa.hayes@smith.russellmitchell.com"}


def test_horde_message_id_is_not_an_email():
    raw = "Message-ID: 20220121064216.Horde.fY9qCdOn@mail.smith.russellmitchell.com"
    assert props(wazuh(1.0, full_log=raw), "email") == set()


def test_email_with_bad_tld_rejected():
    assert props(wazuh(1.0, full_log="foo@bar.php"), "email") == set()


def test_email_contributes_domain():
    record = wazuh(1.0, full_log="to=<a.b@smith.russellmitchell.com>")
    assert "smith.russellmitchell.com" in props(record, "domain")


# --- general --------------------------------------------------------------
def test_all_six_types_always_populated():
    alert = to_alerts([wazuh(1.0)])[0]
    assert set(alert.props) == set(PROPERTY_TYPES)


def test_alert_with_no_properties():
    record = wazuh(1.0, agent_ip="127.0.0.1")
    alert = to_alerts([record])[0]
    assert all(not v for v in alert.props.values())


def test_scan_cap_bounds_work_on_long_line():
    cfg = PropertyConfig(max_scan_chars=64)
    record = wazuh(1.0, agent_ip="10.0.0.1", full_log="A" * 100_000 + " 8.8.8.8")
    alert = to_alerts([record], cfg)[0]
    assert set(alert.props["ip"]) == {"10.0.0.1"}


def test_coverage_floors_on_real_dataset(test_dataset):
    from alertgraph.parsing import load_alerts
    from alertgraph.properties import extract_all

    alerts, _ = load_alerts(test_dataset)
    extract_all(alerts, CFG)
    n = len(alerts)
    coverage = {t: sum(1 for a in alerts if a.props[t]) / n for t in PROPERTY_TYPES}
    assert coverage["ip"] >= 0.99
    assert coverage["domain"] >= 0.02
    assert coverage["host"] >= 0.01
    assert coverage["product_correlation_id"] >= 0.01
