#!/usr/bin/env python3
"""Attach attack labels to AIT-ADS events based on timestamp intervals from a labels CSV.

Each input JSON file is a JSON-Lines file (one JSON object per line). The scenario
name is inferred from the filename prefix (e.g. "fox_aminer.json" -> "fox"), which
is matched against the "scenario" column in the labels CSV.

Supports two timestamp shapes found in this dataset:
  - AMiner events:  LogData.Timestamps -> list of epoch-second floats
  - Wazuh events:   "@timestamp"       -> ISO 8601 string (e.g. 2022-01-15T02:32:32.000000Z)

For each event, if its timestamp falls within [start, end] of a label row for the
matching scenario, the "label" field is set to that row's "attack" value. Otherwise
the event is labeled "benign".

Usage:
    python3 label_events.py --labels labels.csv file1.json [file2.json ...]

Output is written next to each input as "<name>.labeled.json" (JSON-Lines), unless
--stdout-only is used for testing.
"""
import argparse
import bisect
import csv
import json
import os
import sys
from datetime import datetime, timezone


def load_labels(labels_path):
    """Return {scenario: [(start, end, attack), ...]} sorted by start."""
    labels_by_scenario = {}
    with open(labels_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario = row["scenario"].strip()
            attack = row["attack"].strip()
            start = float(row["start"])
            end = float(row["end"])
            labels_by_scenario.setdefault(scenario, []).append((start, end, attack))
    for scenario in labels_by_scenario:
        labels_by_scenario[scenario].sort(key=lambda t: t[0])
    return labels_by_scenario


def infer_scenario(json_path):
    base = os.path.basename(json_path)
    name, _ = os.path.splitext(base)
    return name.split("_")[0]


def extract_timestamp(event):
    """Return an epoch-second float timestamp for the event, or None if not found."""
    log_data = event.get("LogData")
    if isinstance(log_data, dict):
        timestamps = log_data.get("Timestamps")
        if timestamps:
            return float(timestamps[0])

    ts = event.get("@timestamp")
    if ts:
        # e.g. "2022-01-15T02:32:32.000000Z"
        ts = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc).timestamp()

    return None


def make_lookup(intervals):
    """Build a bisect-able lookup over sorted (start, end, attack) intervals.

    Returns a function ts -> attack label ("benign" if no interval matches).
    Intervals are assumed non-overlapping (true for this dataset), so a simple
    bisect on start time plus an end-time check is sufficient.
    """
    starts = [iv[0] for iv in intervals]

    def lookup(ts):
        i = bisect.bisect_right(starts, ts) - 1
        if i >= 0:
            start, end, attack = intervals[i]
            if start <= ts <= end:
                return attack
        return "benign"

    return lookup


def label_file(json_path, labels_by_scenario, out_path, limit=None):
    scenario = infer_scenario(json_path)
    intervals = labels_by_scenario.get(scenario, [])
    if not intervals:
        print(f"warning: no labels found for scenario '{scenario}' "
              f"(from file {json_path}); all events will be 'benign'", file=sys.stderr)
    lookup = make_lookup(intervals)

    n_total = 0
    n_labeled = 0
    n_missing_ts = 0

    with open(json_path, "r") as fin, open(out_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            if limit is not None and n_total >= limit:
                break
            event = json.loads(line)
            ts = extract_timestamp(event)
            if ts is None:
                event["label"] = "benign"
                n_missing_ts += 1
            else:
                label = lookup(ts)
                event["label"] = label
                if label != "benign":
                    n_labeled += 1
            fout.write(json.dumps(event) + "\n")
            n_total += 1

    print(f"{json_path}: scenario='{scenario}', events={n_total}, "
          f"labeled_attack={n_labeled}, missing_timestamp={n_missing_ts} -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="Path to labels.csv")
    parser.add_argument("json_files", nargs="+", help="One or more JSON-Lines event files")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N events per file (for testing)")
    parser.add_argument("--out-suffix", default=".labeled.json",
                         help="Suffix appended to input basename (before extension) for output")
    args = parser.parse_args()

    labels_by_scenario = load_labels(args.labels)

    for json_path in args.json_files:
        base, _ = os.path.splitext(json_path)
        out_path = base + args.out_suffix
        label_file(json_path, labels_by_scenario, out_path, limit=args.limit)


if __name__ == "__main__":
    main()
