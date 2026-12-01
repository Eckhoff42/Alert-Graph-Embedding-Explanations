import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from alertgraph.config import AlertGraphConfig, PropertyConfig
from alertgraph.naming import default_run_name, resolve_run_dir
from alertgraph.pipeline import run, write_artifacts, write_index

NOW = datetime(2026, 9, 16, 8, 45, 0)


@pytest.fixture
def dataset(tmp_path):
    from tests.synthetic import chain

    records = chain(6, srcip="10.0.0.9") + chain(6, t0=9000.0, srcip="10.8.8.8", label="dirb")
    path = tmp_path / "alerts.json"
    path.write_text("\n".join(json.dumps(r) for r in records))
    return path


# --- run naming -----------------------------------------------------------
def test_default_run_name_leads_with_the_timestamp():
    name = default_run_name("data/rm_test.json", AlertGraphConfig(), ["minimal", "full"], now=NOW)
    assert name == "20260916-084500__rm_test__dt30_sz2-200_drop"


def test_run_names_sort_chronologically():
    """A plain `ls` must list runs in the order they happened."""
    stamps = [datetime(2026, 9, 16, h, m, 0) for h, m in
              [(8, 45), (9, 5), (13, 2), (13, 20)]]
    names = [default_run_name("x.json", AlertGraphConfig(), ["minimal", "full"], now=t)
             for t in stamps]
    assert sorted(names) == names
    # Different datasets and settings must not disturb the ordering.
    mixed = [
        default_run_name("zzz.json", AlertGraphConfig(max_size=9), ["full"], now=stamps[0]),
        default_run_name("aaa.json", AlertGraphConfig(), ["minimal"], now=stamps[3]),
    ]
    assert sorted(mixed) == mixed


def test_default_presets_are_omitted_from_the_name():
    both = default_run_name("x.json", AlertGraphConfig(), ["minimal", "full"], now=NOW)
    one = default_run_name("x.json", AlertGraphConfig(), ["full"], now=NOW)
    assert both == "20260916-084500__x__dt30_sz2-200_drop"
    assert one == "20260916-084500__x__dt30_sz2-200_drop_p-full"


def test_run_name_encodes_non_default_knobs():
    config = AlertGraphConfig(
        time_cutoff=7.5, min_size=3, max_size=500, oversize_policy="split",
        properties=PropertyConfig(ip_origins=frozenset({"src_dest"}), ip_origin_in_key=False),
    )
    name = default_run_name("x.json", config, ["full"], now=NOW)
    assert "dt7.5_sz3-500_split" in name
    assert "ip-src_dest" in name and "mergeip" in name


def test_run_timestamp_roundtrips_and_tolerates_custom_names():
    from alertgraph.naming import run_timestamp

    name = default_run_name("x.json", AlertGraphConfig(), ["full"], now=NOW)
    assert run_timestamp(name) == NOW
    assert run_timestamp("my-experiment") is None


def test_run_names_differ_between_configurations():
    a = default_run_name("x.json", AlertGraphConfig(), ["full"], now=NOW)
    b = default_run_name("x.json", AlertGraphConfig(max_size=50), ["full"], now=NOW)
    assert a != b


def test_run_name_is_filesystem_safe():
    config = AlertGraphConfig(properties=PropertyConfig(domain_blocklist=frozenset({"a b/c"})))
    name = default_run_name("weird name/da ta.json", config, ["full"], now=NOW)
    assert re.fullmatch(r"[A-Za-z0-9._+-]+", name)


def test_explicit_run_name_is_used_and_sanitised(tmp_path):
    run_dir = resolve_run_dir(tmp_path, "x.json", AlertGraphConfig(), ["full"],
                              run_name="my experiment/2")
    assert run_dir.name == "my-experiment-2"


# --- markdown report ------------------------------------------------------
def test_report_md_structure_and_image_links(dataset, tmp_path):
    result = run(dataset, presets=("minimal", "full"))
    out = tmp_path / "out"
    write_artifacts(result, out, make_plots=True, draw_examples=2, run_name="demo")
    text = (out / "report.md").read_text()

    assert text.startswith("# Alert graph build")
    assert "**Run** `demo`" in text
    for heading in ("## Dataset", "## Configuration", "## Preset comparison",
                    "## Property coverage", "## Alert retention",
                    "## Preset `minimal`", "## Preset `full`", "## Artifacts"):
        assert heading in text

    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert links, "expected embedded plots"
    for link in links:
        assert not link.startswith("/")
        assert (out / link).exists(), f"broken image link: {link}"


def test_report_md_only_links_plots_that_exist(dataset, tmp_path):
    result = run(dataset, presets=("full",))
    out = tmp_path / "out"
    write_artifacts(result, out, make_plots=False, run_name="noplots")
    text = (out / "report.md").read_text()
    assert re.findall(r"!\[[^\]]*\]\([^)]+\)", text) == []
    assert "## Preset `full`" in text


def test_report_md_reports_per_graph_label_counts(dataset, tmp_path):
    result = run(dataset, presets=("full",))
    out = tmp_path / "out"
    write_artifacts(result, out, make_plots=False, run_name="demo")
    text = (out / "report.md").read_text()
    assert "### Per-graph label counts" in text
    assert "| graph | nodes | edges | label | purity | span | label counts |" in text
    assert "dirb: 6" in text


def test_report_md_surfaces_warnings(dataset, tmp_path):
    from alertgraph.config import AlertGraphConfig

    result = run(dataset, presets=("full",), config=AlertGraphConfig(max_size=3))
    out = tmp_path / "out"
    write_artifacts(result, out, make_plots=False, run_name="warn")
    text = (out / "report.md").read_text()
    assert "> ⚠️" in text and "node_retention" in text


def test_report_md_relative_artifact_links(dataset, tmp_path):
    result = run(dataset, presets=("full",))
    out = tmp_path / "out"
    write_artifacts(result, out, make_plots=False, run_name="demo")
    text = (out / "report.md").read_text()
    for target in ("report.json", "summary.txt", "node_schema.json", "graphs_full.csv"):
        assert f"]({target})" in text
        assert (out / target).exists()


# --- index ----------------------------------------------------------------
def test_index_lists_runs_newest_first(dataset, tmp_path):
    root = tmp_path / "reports"
    names = ["20260101-000000__x__dt30_sz2-200_drop",
             "20260916-084500__x__dt30_sz2-200_drop"]
    for name in names:
        result = run(dataset, presets=("full",))
        write_artifacts(result, root / name, make_plots=False, run_name=name)
    index = write_index(root).read_text()
    assert "2 run(s)" in index
    assert index.index(names[1]) < index.index(names[0])
    assert "2026-09-16 08:45" in index


def test_index_drops_deleted_runs(dataset, tmp_path):
    import shutil

    root = tmp_path / "reports"
    for name in ("20260101-000000__x__dt30_sz2-200_drop",
                 "20260102-000000__x__dt30_sz2-200_drop"):
        result = run(dataset, presets=("full",))
        write_artifacts(result, root / name, make_plots=False, run_name=name)
    shutil.rmtree(root / "20260101-000000__x__dt30_sz2-200_drop")
    index = write_index(root).read_text()
    assert "1 run(s)" in index
    assert "20260101" not in index


def test_index_tolerates_unrelated_directories(tmp_path):
    root = tmp_path / "reports"
    (root / "junk").mkdir(parents=True)
    (root / "broken").mkdir()
    (root / "broken" / "report.json").write_text("not json")
    assert "0 run(s)" in write_index(root).read_text()


class TestGenReportOrdering:
    """`report.json` is written with sorted keys, so rendering from a reloaded
    report must not let the baselines sort above the model."""

    @staticmethod
    def _report(spaces_in_order):
        space = lambda name: {  # noqa: E731
            "name": name,
            "pairs": {"auc_all": 0.5, "n_pairs": 10},
            "retrieval": {"macro_map": 0.1, "macro_p_at_1": 0.1, "per_class": {}},
            "knn": {"macro_f1": 0.1},
            "detection": {"average_precision": 0.1},
            "geometry": {"attack_silhouette": 0.1},
            "unseen": {},
        }
        return {
            "run_name": "gen-test",
            "command": "alertgraph train-gen x",
            "created": "2026-01-01T00:00:00",
            "config": {"pairs": {"p_benign_negative": 0.7}},
            "dataset": {
                "source": "x", "preset": "minimal", "fingerprint": "fp",
                "node_dim": 4, "edge_dim": 11, "n_graphs": 10, "max_benign": 5,
                "median_nodes": 3, "split_sizes": [6, 2, 2], "unseen_classes": [],
                "class_split_counts": {},
            },
            "training": {"n_steps": 1, "best_val_auc": 0.5, "best_step": 1,
                         "elapsed_s": 1.0, "n_threads": 1, "n_parameters": 1,
                         "history": {}},
            "spaces": {name: space(name) for name in spaces_in_order},
            "verdict": {"headline": "x", "detail": []},
        }

    def test_trained_comes_first_however_the_spaces_arrive(self):
        from alertgraph.gen.report import render

        alphabetical = render(self._report(["meanpool", "trained", "untrained"]))
        natural = render(self._report(["trained", "untrained", "meanpool"]))
        assert alphabetical == natural

        rows = [line for line in alphabetical.splitlines() if line.startswith("| Trained GEN")
                or line.startswith("| Untrained") or line.startswith("| Mean-pooled")]
        assert rows[0].startswith("| Trained GEN"), rows
