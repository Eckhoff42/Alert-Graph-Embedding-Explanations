"""The end-to-end run: artifacts, report shape, and the baseline comparison."""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from alertgraph.gen.config import (  # noqa: E402
    DataConfig,
    GenConfig,
    ModelConfig,
    TrainConfig,
)
from alertgraph.gen.runner import run, run_name  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A real build over synthetic alerts.

    The vendored `russellmitchell_test.json` slice keeps only three graphs and
    drops every attack class, so it cannot exercise a pairwise objective. These
    alerts go through the genuine parse -> extract -> build -> vectorise ->
    save path, just with a label mix that has something to learn.
    """
    import json

    from alertgraph.config import AlertGraphConfig, FeatureConfig
    from alertgraph.io import save_graphs
    from alertgraph.pipeline import run as build_run

    from tests.synthetic import wazuh

    records, t0 = [], 1_000_000.0
    plan = [("benign", 60), ("cracking", 10), ("dnsteal", 8), ("dirb", 6), ("webshell", 1)]
    stream = 0
    for label, n_graphs in plan:
        for _ in range(n_graphs):
            stream += 1
            for i in range(4):
                records.append(wazuh(
                    t0 + stream * 1000 + i, label=label,
                    srcip=f"10.{stream // 250}.{stream % 250}.{i % 3}",
                    agent_ip=f"10.0.0.{stream % 7}",
                    description=f"{label} rule", groups=(label,),
                    uid=f"{label}-{stream}-{i}",
                ))

    out = tmp_path_factory.mktemp("build")
    source = out / "alerts.json"
    source.write_text("\n".join(json.dumps(r) for r in records))

    result = build_run(source, presets=("minimal",),
                       config=AlertGraphConfig(time_cutoff=30.0),
                       feature_config=FeatureConfig())
    graphs = result.presets["minimal"].graphs
    save_graphs(graphs, out / "graphs_minimal.pkl", preset="minimal",
                node_feature_dim=len(graphs[0].nodes[0]["x"]),
                node_schema_fingerprint="test", compress=False)
    return out


def small_config() -> GenConfig:
    return GenConfig(
        data=DataConfig(max_benign=120),
        model=ModelConfig(graph_rep_dim=32, n_prop_layers=2),
        training=TrainConfig(n_steps=40, batch_size=8, eval_every=20,
                             n_val_pairs=80, n_test_pairs=120, n_threads=2),
    )


class TestRun:
    def test_writes_the_expected_artifacts(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="unit")
        names = {p.name for p in result.written}
        assert {"report.md", "report.json", "model.pt", "feature_stats.npz",
                "embeddings.npz"} <= names
        assert {"pca_embeddings.png", "pair_distance_hist.png",
                "training_curves.png"} <= names

    def test_report_json_is_serialisable_and_complete(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="unit2",
                     make_plots=False)
        loaded = json.loads((result.run_dir / "report.json").read_text())
        assert set(loaded["spaces"]) == {"trained", "untrained", "meanpool"}
        assert loaded["dataset"]["fingerprint"] == "test"
        assert loaded["verdict"]["headline"]

    def test_every_space_goes_through_the_same_metrics(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="unit3",
                     make_plots=False)
        keys = [set(s["retrieval"]) for s in result.report["spaces"].values()]
        assert keys[0] == keys[1] == keys[2]

    def test_report_markdown_states_the_verdict(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="unit4",
                     make_plots=False)
        text = (result.run_dir / "report.md").read_text()
        assert result.report["verdict"]["headline"] in text
        assert "benign" in text


class TestRunName:
    def test_carries_the_scenario_and_the_settings(self, tmp_path):
        source = tmp_path / "20260916-165551__harrison.combined__dt10" / "graphs_minimal.pkl.gz"
        source.parent.mkdir(parents=True)
        name = run_name(source, GenConfig(training=TrainConfig(n_steps=500)))
        assert name.startswith("gen-")
        assert "harrison.combined" in name
        assert "n500" in name


class TestExportedArrays:
    """The npz is the only data source a viewer needs, so its contents are a contract."""

    def test_carries_everything_needed_to_redraw_the_run(self, built, tmp_path):
        import numpy as np

        result = run(built, small_config(), out_root=tmp_path, name="export",
                     make_plots=False)
        with np.load(result.run_dir / "embeddings.npz", allow_pickle=False) as data:
            keys = set(data.files)
            n = len(data["labels"])
            assert {"labels", "graph_ids", "n_nodes", "n_edges",
                    "pair_left", "pair_right", "pair_labels", "pair_kinds"} <= keys
            for space in ("trained", "untrained", "meanpool"):
                assert data[f"emb_{space}"].shape[0] == n
                assert len(data[f"pair_score_{space}"]) == len(data["pair_labels"])
                assert len(data[f"detect_score_{space}"]) == n
            # Pair indices address the exported table, not the training dataset.
            assert data["pair_left"].max() < n and data["pair_right"].max() < n
            assert data["graph_ids"].min() >= 0
            assert (data["n_nodes"] >= 2).all()


class TestJsonValidity:
    def test_report_json_has_no_nan_tokens(self, built, tmp_path):
        """`json.dumps` emits bare NaN, which no other JSON parser accepts.

        Several metrics are legitimately undefined (a silhouette over one class,
        an AUC with one label present); they must land as null, not as a token
        that makes the file unreadable outside Python.
        """
        result = run(built, small_config(), out_root=tmp_path, name="jsonsafe",
                     make_plots=False)
        text = (result.run_dir / "report.json").read_text()
        assert "NaN" not in text and "Infinity" not in text
        # Re-parse the strict way Python's own loader would refuse to.
        json.loads(text, parse_constant=_reject)


def _reject(token: str):
    raise AssertionError(f"report.json contains the non-JSON constant {token!r}")


@pytest.fixture(scope="module")
def built_pair(tmp_path_factory):
    """Two build runs in one feature space, so they can be pooled.

    Both hold the same attack classes, which is what lets a cross-file positive
    pair exist at all.
    """
    import json

    from alertgraph.config import AlertGraphConfig, FeatureConfig
    from alertgraph.features import NodeFeatureSchema
    from alertgraph.io import save_graphs
    from alertgraph.pipeline import run as build_run

    from tests.synthetic import wazuh

    root = tmp_path_factory.mktemp("pooled")
    schema = None
    for scenario, octet in (("alpha", 11), ("bravo", 22)):
        records, t0, stream = [], 1_000_000.0, 0
        for label, n_graphs in (("benign", 40), ("cracking", 8), ("dnsteal", 6)):
            for _ in range(n_graphs):
                stream += 1
                for i in range(4):
                    records.append(wazuh(
                        t0 + stream * 1000 + i, label=label,
                        srcip=f"{octet}.{stream // 250}.{stream % 250}.{i % 3}",
                        agent_ip=f"{octet}.0.0.{stream % 7}",
                        description=f"{label} rule", groups=(label,),
                        uid=f"{scenario}-{label}-{stream}-{i}",
                    ))

        directory = root / scenario
        directory.mkdir()
        source = directory / "alerts.json"
        source.write_text("\n".join(json.dumps(r) for r in records))

        result = build_run(source, presets=("minimal",),
                           config=AlertGraphConfig(time_cutoff=30.0),
                           feature_config=FeatureConfig(), schema=schema)
        # The first run fits the vocabularies; the second reuses them, which is
        # exactly what `--node-schema` does and what makes pooling legal.
        schema = result.schema
        graphs = result.presets["minimal"].graphs
        save_graphs(graphs, directory / "graphs_minimal.pkl", preset="minimal",
                    node_feature_dim=schema.feature_dim,
                    node_schema_fingerprint=schema.fingerprint, compress=False)
        (directory / "report.json").write_text(json.dumps(
            {"dataset": {"path": f"/data/{scenario}.combined.json"}}))
    return [root / "alpha", root / "bravo"]


class TestRunNaming:
    """A run directory is a URL path segment for a viewer, so it has to be one."""

    def test_a_plus_never_reaches_the_directory_name(self, built_pair, tmp_path):
        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"], name="gen-fold-alpha+bravo")

        assert "+" not in result.run_dir.name
        assert result.run_dir.name == "gen-fold-alpha-bravo"
        # The report has to agree with the directory, or the dashboard links to
        # one and reads the other.
        assert result.report["run_name"] == result.run_dir.name
        assert result.run_dir.is_dir()

    def test_a_generated_name_is_routable(self, built_pair, tmp_path):
        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"])

        assert re.fullmatch(r"[A-Za-z0-9._-]+", result.run_dir.name), result.run_dir.name
        assert "holdout-bravo" in result.run_dir.name


class TestCrossScenarioRun:
    def test_tests_on_the_held_out_file_alone(self, built_pair, tmp_path):
        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"], name="fold")
        report = result.report

        assert report["scenarios"]["holdout"] == ["bravo"]
        assert report["scenarios"]["train"] == ["alpha"]
        assert report["scenarios"]["per_scenario"]["bravo"]["role"] == "test"
        assert report["scenarios"]["per_scenario"]["alpha"]["split_sizes"]["test"] == 0

    def test_draws_pairs_both_within_and_across_the_files(self, built_pair, tmp_path):
        result = run(built_pair, small_config(), out_root=tmp_path, name="mix")
        counts = result.report["scenarios"]["training_pairs"]["counts"]

        assert counts.get("same_file", 0) > 0
        assert counts.get("cross_file", 0) > 0

    def test_scores_the_two_pair_origins_separately(self, built_pair, tmp_path):
        result = run(built_pair, small_config(), out_root=tmp_path, name="origins")
        pairs = result.report["spaces"]["trained"]["pairs"]

        assert pairs["n_same_file"] > 0
        assert pairs["n_cross_file"] > 0
        assert "auc_same_file" in pairs and "auc_cross_file" in pairs

    def test_exports_the_scenario_of_every_held_out_graph(self, built_pair, tmp_path):
        import numpy as np

        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"], name="export")
        with np.load(result.run_dir / "embeddings.npz") as data:
            assert set(data["scenarios"].tolist()) == {"bravo"}
            assert len(data["pair_origins"]) == len(data["pair_labels"])

    def test_refuses_a_holdout_when_only_one_run_was_given(self, built_pair, tmp_path):
        with pytest.raises(ValueError, match="more than one build run"):
            run(built_pair[0], small_config(), out_root=tmp_path,
                holdout_scenarios=["bravo"], name="nope")


class TestTrainingCorpusArtifacts:
    """The gallery is a second contract: the dashboard reads it to show the lookup."""

    def test_writes_the_corpus_it_matched_against(self, built, tmp_path):
        import numpy as np

        result = run(built, small_config(), out_root=tmp_path, name="gallery",
                     make_plots=False)
        n_train = result.report["dataset"]["split_sizes"][0]

        with np.load(result.run_dir / "gallery.npz", allow_pickle=False) as data:
            assert len(data["labels"]) == n_train
            assert {"labels", "scenarios", "graph_ids", "n_nodes", "n_edges"} <= set(data.files)
            for space in ("trained", "untrained", "meanpool"):
                assert data[f"emb_{space}"].shape[0] == n_train

        gallery = result.report["spaces"]["trained"]["gallery"]
        assert gallery["available"] is True
        assert gallery["n_reference"] == n_train
        assert sum(gallery["gallery_class_counts"].values()) == n_train

    def test_the_per_graph_lookup_is_exported_beside_the_embeddings(self, built, tmp_path):
        """Precomputed, so the dashboard cannot disagree with the report.

        Recomputing these in the browser means float64 distances over float32
        storage, which reorders near-ties -- the clicked point would then name
        a different neighbour than report.json does.
        """
        import numpy as np

        result = run(built, small_config(), out_root=tmp_path, name="gallerycols",
                     make_plots=False)
        n_test = result.report["dataset"]["split_sizes"][2]
        classes = result.report["spaces"]["trained"]["gallery"]["gallery_classes"]

        with np.load(result.run_dir / "embeddings.npz", allow_pickle=False) as data:
            assert list(data["gallery_class_names"]) == classes
            for space in ("trained", "untrained", "meanpool"):
                assert len(data[f"gallery_predicted_{space}"]) == n_test
                assert len(data[f"gallery_pred_distance_{space}"]) == n_test
                assert data[f"gallery_nn_index_{space}"].shape[0] == n_test
                assert data[f"gallery_class_distance_{space}"].shape == (n_test, len(classes))
                # Neighbour ids address gallery.npz, and come back nearest first.
                index = data[f"gallery_nn_index_{space}"]
                distance = data[f"gallery_nn_distance_{space}"]
                assert index.min() >= 0
                assert index.max() < result.report["dataset"]["split_sizes"][0]
                assert (np.diff(distance, axis=1) >= -1e-4).all()
                # Every predicted label is one the corpus can actually produce.
                assert set(data[f"gallery_predicted_{space}"].tolist()) <= set(classes)

    def test_the_export_can_be_turned_off_without_losing_the_metrics(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="nogallery",
                     make_plots=False, export_gallery=False)

        assert not (result.run_dir / "gallery.npz").exists()
        assert result.report["spaces"]["trained"]["gallery"]["available"] is True

    def test_a_random_split_is_labelled_as_one(self, built, tmp_path):
        """Naming the split is the caveat: by-graph shares files across the line."""
        result = run(built, small_config(), out_root=tmp_path, name="bygraph",
                     make_plots=False)
        assert result.report["spaces"]["trained"]["gallery"]["split_kind"] == "by_graph"
        assert result.report["dataset"]["gallery"]["split_kind"] == "by_graph"

    def test_every_space_is_scored_against_the_same_corpus(self, built, tmp_path):
        result = run(built, small_config(), out_root=tmp_path, name="samecorpus",
                     make_plots=False)
        blocks = [s["gallery"] for s in result.report["spaces"].values()]
        assert len({b["n_reference"] for b in blocks}) == 1
        assert len({tuple(b["gallery_classes"]) for b in blocks}) == 1
        assert {frozenset(b["retrieval"]) for b in blocks} == {frozenset(blocks[0]["retrieval"])}


class TestVerdict:
    def test_the_status_agrees_with_the_metrics_it_lists(self, built, tmp_path):
        """So the dashboard can stop matching on the prose."""
        result = run(built, small_config(), out_root=tmp_path, name="verdict",
                     make_plots=False)
        verdict = result.report["verdict"]

        assert verdict["status"] in {"better", "mixed", "worse"}
        assert verdict["metrics"]
        assert len(verdict["detail"]) == len(verdict["metrics"])
        wins = [m["better"] for m in verdict["metrics"]]
        expected = "better" if all(wins) else "worse" if not any(wins) else "mixed"
        assert verdict["status"] == expected
        # The gallery is available here, so the operational metrics are the ones judged.
        assert "gallery_macro_map" in {m["key"] for m in verdict["metrics"]}


class TestReevaluate:
    """Re-scoring a finished run must be the same code, not a parallel path."""

    def test_reproduces_the_metrics_without_retraining(self, built, tmp_path):
        from alertgraph.gen.runner import reevaluate

        first = run(built, small_config(), out_root=tmp_path, name="reeval",
                    make_plots=False)
        again = reevaluate(first.run_dir, [built], make_plots=False)

        assert again.run_dir == first.run_dir
        assert again.report["run_name"] == first.report["run_name"]
        # Compared through `_json_safe`, which turns the legitimately-undefined
        # metrics into null: a plain `==` on dicts holding NaN is never true.
        for space in ("trained", "untrained", "meanpool"):
            assert _canonical(again.report["spaces"][space]) == \
                   _canonical(first.report["spaces"][space]), space
        assert again.report["dataset"] == first.report["dataset"]
        assert _canonical(again.report["verdict"]) == _canonical(first.report["verdict"])
        # The training half is carried through, not recomputed.
        assert again.report["training"] == first.report["training"]
        assert again.report["created"] == first.report["created"]
        assert again.report["reevaluated"]

    def test_refuses_when_the_split_no_longer_reproduces(self, built, tmp_path):
        """A silent split drift would write real-looking numbers for other graphs."""
        import json

        from alertgraph.gen.runner import reevaluate

        first = run(built, small_config(), out_root=tmp_path, name="drift",
                    make_plots=False)
        report = json.loads((first.run_dir / "report.json").read_text())
        report["dataset"]["split_sizes"] = [1, 1, 1]
        (first.run_dir / "report.json").write_text(json.dumps(report))

        with pytest.raises(ValueError, match="different split_sizes"):
            reevaluate(first.run_dir, [built], make_plots=False)

    def test_refuses_a_model_from_another_feature_space(self, built, tmp_path):
        import torch

        from alertgraph.gen.runner import reevaluate

        first = run(built, small_config(), out_root=tmp_path, name="wrongspace",
                    make_plots=False)
        state = torch.load(first.run_dir / "model.pt", weights_only=False)
        state["fingerprint"] = "somethingelse"
        torch.save(state, first.run_dir / "model.pt")

        with pytest.raises(ValueError, match="fingerprint"):
            reevaluate(first.run_dir, [built], make_plots=False)


class TestGalleryAcrossScenarios:
    def test_a_held_out_file_is_scored_against_the_whole_corpus(self, built_pair, tmp_path):
        """Queries narrow to one file; what you already know does not."""
        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"], name="galleryfold", make_plots=False)
        trained = result.report["spaces"]["trained"]

        assert trained["gallery"]["split_kind"] == "by_scenario"
        assert result.report["dataset"]["gallery"]["split_kind"] == "by_scenario"
        # One held-out file means no per-scenario breakdown, but the pooled
        # block still had to be computed against the full training corpus.
        assert trained["gallery"]["n_reference"] == result.report["dataset"]["split_sizes"][0]

    def test_the_corpus_holds_no_graph_from_the_held_out_file(self, built_pair, tmp_path):
        import numpy as np

        result = run(built_pair, small_config(), out_root=tmp_path,
                     holdout_scenarios=["bravo"], name="galleryclean", make_plots=False)
        with np.load(result.run_dir / "gallery.npz") as data:
            assert set(data["scenarios"].tolist()) == {"alpha"}


def _canonical(block) -> str:
    """A comparable form of a metric block, with NaN rendered as null."""
    import json

    from alertgraph.gen.runner import _json_safe

    return json.dumps(_json_safe(block), sort_keys=True)


class TestCombinedRun:
    """All files pooled, nothing held out: a 70/20/10 split by graph over the lot."""

    def test_trains_on_a_70_20_10_split_of_every_file(self, built_pair, tmp_path):
        config = small_config()
        config = GenConfig(data=DataConfig(max_benign=120, train_frac=0.7, val_frac=0.2),
                           model=config.model, training=config.training)
        report = run(built_pair, config, out_root=tmp_path, name="combined").report

        train, val, test = report["dataset"]["split_sizes"]
        total = train + val + test
        # Per-class rounding moves a few graphs, so only roughly 70/20/10.
        assert train / total == pytest.approx(0.7, abs=0.05)
        assert val / total == pytest.approx(0.2, abs=0.05)
        assert test / total == pytest.approx(0.1, abs=0.05)
        assert report["scenarios"]["holdout"] == []
        # Both files contribute test graphs, unlike a holdout fold.
        for entry in report["scenarios"]["per_scenario"].values():
            assert entry["split_sizes"]["test"] > 0


class TestCheckpoints:
    def test_save_every_scores_each_checkpoint_as_a_sibling_run(self, built, tmp_path):
        base = small_config()
        config = GenConfig(data=base.data, model=base.model, training=TrainConfig(
            n_steps=40, batch_size=8, eval_every=20, n_val_pairs=80,
            n_test_pairs=120, n_threads=2, save_every=20))
        result = run(built, config, out_root=tmp_path, name="ckpt", make_plots=False)
        saved = result.report["training"]["checkpoints"]
        assert [c["step"] for c in saved] == [20, 40]
        assert all(c["val_auc"] is not None for c in saved)
        for step in (20, 40):
            assert (result.run_dir / "checkpoints" / f"step{step:07d}.pt").exists()
            sibling = tmp_path / f"ckpt-step{step:07d}"
            report = json.loads((sibling / "report.json").read_text())
            assert report["run_name"] == sibling.name
            assert report["training"]["checkpoint_step"] == step
            assert report["training"]["checkpoint_of"] == "ckpt"

    def test_checkpoints_can_be_scored_later(self, built, tmp_path):
        from alertgraph.gen.runner import score_checkpoints

        base = small_config()
        config = GenConfig(data=base.data, model=base.model, training=TrainConfig(
            n_steps=40, batch_size=8, eval_every=20, n_val_pairs=80,
            n_test_pairs=120, n_threads=2, save_every=20))
        result = run(built, config, out_root=tmp_path, name="later",
                     make_plots=False, eval_checkpoints=False)
        assert not (tmp_path / "later-step0000020").exists()
        scored = score_checkpoints(result.run_dir, built, steps=[20], make_plots=False)
        assert [r.run_dir.name for r in scored] == ["later-step0000020"]
        with pytest.raises(ValueError, match="no checkpoint"):
            score_checkpoints(result.run_dir, built, steps=[30])
