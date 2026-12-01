#!/usr/bin/env python3
"""Combine per-scenario AMiner and Wazuh event files into one chronologically
ordered file, interleaved by timestamp.

Each scenario has two source files (e.g. "fox_aminer.labeled.json" and
"fox_wazuh.labeled.json"). This script streams both files in parallel and
writes out a single file where every event appears in ascending timestamp
order, regardless of which source it came from. Ties (equal timestamps) may
be broken either way.

Both AMiner-style ("LogData.Timestamps": [epoch_float, ...]) and Wazuh-style
("@timestamp": ISO8601 string) events are supported. Each output event gets
a "source" field ("aminer" or "wazuh") added so provenance is preserved.

This does NOT require loading either file into memory: it assumes each input
file is already sorted ascending by its own timestamp (true for this dataset
- verified against the raw AIT-ADS logs), and does an O(1)-memory streaming
merge, like the merge step of mergesort. If out-of-order events are detected
within a single source file, a warning is printed (the output may then be
only approximately sorted).

Usage:
    # Combine one scenario explicitly:
    python3 combine_events.py --aminer fox_aminer.labeled.json --wazuh fox_wazuh.labeled.json -o fox_combined.json

    # Auto-discover all scenarios in a directory (pairs of "<scenario>_aminer<suffix>"
    # and "<scenario>_wazuh<suffix>") and combine each:
    python3 combine_events.py --dir /path/to/ait_ads --suffix .labeled.json
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone


def iter_json_objects(path, chunk_size=1024 * 1024):
    """Yield successive top-level JSON objects from a file, one at a time.

    Works whether the file has one compact JSON object per line, or is
    pretty-printed with each object spanning multiple indented lines -
    concatenated JSON values are decoded incrementally so the whole file
    never has to be held in memory at once.
    """
    decoder = json.JSONDecoder()
    buf = ""
    with open(path, "r") as f:
        while True:
            chunk = f.read(chunk_size)
            if chunk:
                buf += chunk
            buf = buf.lstrip()
            while buf:
                try:
                    obj, idx = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    break  # not enough data yet for a full object
                yield obj
                buf = buf[idx:].lstrip()
            if not chunk:
                break
    if buf.strip():
        raise ValueError(
            f"{path}: file ends with an incomplete/unparsed JSON object "
            f"(the file looks truncated or corrupted) - leftover data: {buf[:200]!r}"
        )


def extract_timestamp(event):
    """Return an epoch-second float timestamp for the event, or None if not found."""
    log_data = event.get("LogData")
    if isinstance(log_data, dict):
        timestamps = log_data.get("Timestamps")
        if timestamps:
            return float(timestamps[0])

    ts = event.get("@timestamp")
    if ts:
        ts = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc).timestamp()

    return None


def timestamped_stream(path, source):
    """Yield (timestamp, event) tuples from path, tagging each event with its
    source and warning once if timestamps go backwards within this file."""
    prev_ts = None
    n_missing = 0
    for event in iter_json_objects(path):
        ts = extract_timestamp(event)
        if ts is None:
            n_missing += 1
            continue
        if prev_ts is not None and ts < prev_ts:
            print(f"warning: {path} is not sorted by timestamp "
                  f"({ts} follows {prev_ts}); combined output order "
                  f"may be only approximate from this point on", file=sys.stderr)
        prev_ts = ts
        event = dict(event)
        event["source"] = source
        yield ts, event
    if n_missing:
        print(f"warning: {path}: skipped {n_missing} event(s) with no timestamp", file=sys.stderr)


def combine(aminer_path, wazuh_path, out_path):
    a_gen = timestamped_stream(aminer_path, "aminer")
    w_gen = timestamped_stream(wazuh_path, "wazuh")

    a_head = next(a_gen, None)
    w_head = next(w_gen, None)

    n_out = 0
    with open(out_path, "w") as fout:
        while a_head is not None or w_head is not None:
            if w_head is None or (a_head is not None and a_head[0] <= w_head[0]):
                _, event = a_head
                fout.write(json.dumps(event) + "\n")
                a_head = next(a_gen, None)
            else:
                _, event = w_head
                fout.write(json.dumps(event) + "\n")
                w_head = next(w_gen, None)
            n_out += 1

    print(f"{aminer_path} + {wazuh_path} -> {out_path}: wrote {n_out} events")


def discover_scenarios(directory, suffix):
    aminer_files = glob.glob(os.path.join(directory, f"*_aminer{suffix}"))
    pairs = []
    for aminer_path in sorted(aminer_files):
        base = os.path.basename(aminer_path)
        scenario = base[: -len(f"_aminer{suffix}")]
        wazuh_path = os.path.join(directory, f"{scenario}_wazuh{suffix}")
        if os.path.exists(wazuh_path):
            pairs.append((scenario, aminer_path, wazuh_path))
        else:
            print(f"warning: no matching wazuh file for scenario '{scenario}' "
                  f"(expected {wazuh_path})", file=sys.stderr)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aminer", help="Path to a single AMiner event file")
    parser.add_argument("--wazuh", help="Path to a single Wazuh event file")
    parser.add_argument("-o", "--output", help="Output path for the single-pair mode")

    parser.add_argument("--dir", help="Directory to auto-discover <scenario>_aminer/_wazuh pairs in")
    parser.add_argument("--suffix", default=".labeled.json",
                         help="Filename suffix used to find/discover input files (default: .labeled.json)")
    parser.add_argument("--out-suffix", default=".combined.json",
                         help="Suffix for auto-discovered output files (default: .combined.json)")
    parser.add_argument("--out-dir", help="Directory for auto-discovered output files (default: same as --dir)")
    args = parser.parse_args()

    if args.aminer or args.wazuh:
        if not (args.aminer and args.wazuh and args.output):
            parser.error("--aminer, --wazuh and --output must all be given together")
        combine(args.aminer, args.wazuh, args.output)
        return

    if not args.dir:
        parser.error("either --aminer/--wazuh/--output, or --dir, must be given")

    out_dir = args.out_dir or args.dir
    pairs = discover_scenarios(args.dir, args.suffix)
    if not pairs:
        print(f"no <scenario>_aminer{args.suffix} / <scenario>_wazuh{args.suffix} "
              f"pairs found in {args.dir}", file=sys.stderr)
        sys.exit(1)

    for scenario, aminer_path, wazuh_path in pairs:
        out_path = os.path.join(out_dir, f"{scenario}{args.out_suffix}")
        combine(aminer_path, wazuh_path, out_path)


if __name__ == "__main__":
    main()
