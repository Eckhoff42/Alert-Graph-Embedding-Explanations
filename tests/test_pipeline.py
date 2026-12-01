import json
import re

import pytest

from alertgraph.cli import main
from alertgraph.pipeline import run, write_artifacts
from tests.synthetic import chain


@pytest.fixture
def small_dataset(tmp_path):
    records = chain(6, srcip="10.0.0.9") + chain(6, t0=9000.0, srcip="10.8.8.8", label="dirb")
    path = tmp_path / "alerts.json"
    path.write_text("\n".join(json.dumps(r) for r in records))
    return path


def test_end_to_end_both_presets(small_dataset):
    result = run(small_dataset, presets=("minimal", "full"), config=None)
    assert set(result.presets) == {"minimal", "full"}
    for preset_result in result.presets.values():
        assert preset_result.graphs
        for graph in preset_result.graphs:
            assert graph.nodes[0]["x"].shape == (result.schema.feature_dim,)


def test_node_vectors_identical_across_presets(small_dataset):
    import numpy as np

    result = run(small_dataset, presets=("minimal", "full"))
    by_preset = {
        name: {d["alert_uid"]: d["x"] for _, d in res.graphs[0].nodes(data=True)}
        for name, res in result.presets.items()
    }
    shared = set(by_preset["minimal"]) & set(by_preset["full"])
    assert shared
    for uid in shared:
        assert np.array_equal(by_preset["minimal"][uid], by_preset["full"][uid])


def test_write_artifacts(small_dataset, tmp_path):
    result = run(small_dataset, presets=("minimal", "full"))
    out = tmp_path / "out"
    written = write_artifacts(result, out, make_plots=True, draw_examples=1)
    assert (out / "report.json").exists()
    assert (out / "summary.txt").exists()
    assert (out / "graphs_minimal.csv").exists()
    assert (out / "graphs_full.csv").exists()
    assert (out / "node_schema.json").exists()
    assert (out / "report.md").exists()
    pngs = list((out / "plots").glob("*.png"))
    assert pngs and all(p.stat().st_size > 0 for p in pngs)
    payload = json.loads((out / "report.json").read_text())
    assert set(payload["presets"]) == {"minimal", "full"}
    assert payload["comparison"]["n_graphs"]


def test_pipeline_is_deterministic(small_dataset, tmp_path):
    outputs = []
    for i in range(2):
        result = run(small_dataset, presets=("full",))
        out = tmp_path / f"run{i}"
        write_artifacts(result, out, make_plots=False, run_name="fixed")
        payload = json.loads((out / "report.json").read_text())
        payload.pop("elapsed_s")
        outputs.append(json.dumps(payload, sort_keys=True))
    assert outputs[0] == outputs[1]


def test_cli_writes_into_a_named_run_dir(small_dataset, tmp_path, capsys):
    root = tmp_path / "cli"
    code = main(["build", str(small_dataset), "--out", str(root),
                 "--no-plots", "--max-size", "100"])
    assert code == 0
    assert "[minimal]" in capsys.readouterr().out
    runs = [p for p in root.iterdir() if p.is_dir()]
    assert len(runs) == 1
    assert re.fullmatch(r"\d{8}-\d{6}__alerts__dt30_sz2-100_drop", runs[0].name)
    assert (runs[0] / "report.json").exists()
    assert (runs[0] / "report.md").exists()
    assert (root / "index.md").exists()


def test_cli_run_name_override_and_repeat_runs(small_dataset, tmp_path):
    root = tmp_path / "runs"
    for name in ("first", "second"):
        assert main(["build", str(small_dataset), "--run-name", name,
                     "--out", str(root), "--no-plots"]) == 0
    assert {p.name for p in root.iterdir() if p.is_dir()} == {"first", "second"}
    index = (root / "index.md").read_text()
    assert "first/report.md" in index and "second/report.md" in index


def test_cli_single_preset_and_limit(small_dataset, tmp_path):
    root = tmp_path / "c2"
    assert main(["build", str(small_dataset), "--preset", "minimal",
                 "--limit", "4", "--out", str(root), "--no-plots"]) == 0
    run_dir = next(p for p in root.iterdir() if p.is_dir())
    payload = json.loads((run_dir / "report.json").read_text())
    assert set(payload["presets"]) == {"minimal"}
    assert payload["dataset"]["n_parsed"] == 4


def test_cli_missing_dataset_exits_2(tmp_path):
    assert main(["build", str(tmp_path / "nope.json"), "--out", str(tmp_path)]) == 2


def test_cli_bad_config_exits_2(small_dataset, tmp_path):
    assert main([
        "build", str(small_dataset), "--max-size", "1", "--min-size", "5",
        "--out", str(tmp_path), "--no-plots",
    ]) == 2


@pytest.mark.slow
def test_real_test_file_baseline(test_dataset):
    """Pins the measured baseline on the development dataset."""
    result = run(test_dataset, presets=("minimal", "full"))
    assert result.dataset["n_parsed"] == 4913
    assert result.dataset["n_parse_errors"] == 0

    import collections

    labels = collections.Counter(a.label for a in result.alerts)
    assert labels == {"dirb": 4522, "service_scans": 367, "benign": 16, "network_scans": 8}

    for preset in ("minimal", "full"):
        report = result.presets[preset].report
        comp = report["components"]
        assert comp["n_kept"] == 3
        assert comp["n_nodes_kept"] == 20
        assert comp["dropped_oversize_sizes"] == [4889]
        assert report["labels"]["graphs_per_label"] == {"benign": 2, "network_scans": 1}
        assert report["property_coverage"]["ip"]["coverage"] >= 0.99


@pytest.mark.slow
def test_split_policy_recovers_attacks(test_dataset):
    from alertgraph.config import AlertGraphConfig

    result = run(test_dataset, presets=("minimal",),
                 config=AlertGraphConfig(oversize_policy="split"), vectorise=False)
    report = result.presets["minimal"].report
    assert report["components"]["node_retention"] > 0.99
    assert "dirb" in report["labels"]["graphs_per_label"]


@pytest.mark.slow
@pytest.mark.parametrize("max_key_share,edges,graphs,retention", [
    (1.0, 5010, 3, 0.004070832485243233),
    (0.85, 434, 4, 0.004884998982291879),
])
def test_burst_merge_off_matches_pre_burst_build(test_dataset, max_key_share, edges,
                                                 graphs, retention):
    """Numbers measured before burst merge existed; burst_merge=False must not move them."""
    from alertgraph.config import AlertGraphConfig

    result = run(test_dataset, presets=("minimal",), vectorise=False,
                 config=AlertGraphConfig(max_key_share=max_key_share))
    report = result.presets["minimal"].report
    assert report["build"]["n_edges"] == edges
    assert report["graphs"]["n_graphs"] == graphs
    assert report["components"]["node_retention"] == retention


@pytest.mark.slow
def test_burst_merge_keeps_scanner_attacks(test_dataset):
    from alertgraph.config import AlertGraphConfig

    result = run(test_dataset, presets=("linked4",), vectorise=False,
                 config=AlertGraphConfig(burst_merge=True))
    report = result.presets["linked4"].report
    assert report["components"]["n_dropped_oversize"] == 0
    assert "dirb" in report["labels"]["graphs_per_label"]
