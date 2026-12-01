"""Encoding, splitting and batching of graphs for the embedding network."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from alertgraph.gen.config import DataConfig
from alertgraph.gen.data import (
    EncodedGraph,
    FeatureStats,
    collate,
    encode_graph,
    load_dataset,
    resolve_graph_file,
    scenario_name,
    split_graphs,
)

from tests.gen_helpers import EDGE_DIM, NODE_DIM, make_graph, make_set


def toy_nx(n: int = 4, label: str = "dirb") -> nx.DiGraph:
    g = nx.DiGraph()
    g.graph["y"] = label
    for i in range(n):
        g.add_node(i, x=np.full(NODE_DIM, float(i), dtype=np.float32))
    for i in range(n - 1):
        g.add_edge(i, i + 1, edge_attr=np.full(EDGE_DIM, float(i), dtype=np.float32))
    return g


class TestEncode:
    def test_round_trips_features_in_node_id_order(self):
        encoded = encode_graph(toy_nx(4))
        assert encoded.x.shape == (4, NODE_DIM)
        assert encoded.x.dtype == np.float32
        assert encoded.y == "dirb"
        np.testing.assert_array_equal(encoded.x[:, 0], [0, 1, 2, 3])

    def test_keeps_edge_direction(self):
        encoded = encode_graph(toy_nx(4))
        np.testing.assert_array_equal(encoded.src, [0, 1, 2])
        np.testing.assert_array_equal(encoded.dst, [1, 2, 3])

    def test_rejects_non_contiguous_node_ids(self):
        g = toy_nx(3)
        nx.relabel_nodes(g, {2: 9}, copy=False)
        with pytest.raises(ValueError, match="node ids"):
            encode_graph(g)

    def test_explains_missing_vectors(self):
        g = toy_nx(3)
        del g.nodes[0]["x"]
        with pytest.raises(ValueError, match="no node vectors"):
            encode_graph(g)


class TestCollate:
    def test_offsets_edges_into_the_batch(self):
        graphs = [make_graph("a", 3, seed=1), make_graph("b", 4, seed=2)]
        batch = collate(graphs)

        assert batch.n_graphs == 2
        assert batch.node_features.shape == (7, NODE_DIM)
        # Second graph's edges are shifted past the first graph's 3 nodes.
        np.testing.assert_array_equal(batch.from_idx, [0, 1, 3, 4, 5])
        np.testing.assert_array_equal(batch.to_idx, [1, 2, 4, 5, 6])

    def test_graph_idx_tags_every_node(self):
        batch = collate([make_graph("a", 3), make_graph("b", 4), make_graph("c", 2)])
        np.testing.assert_array_equal(batch.graph_idx, [0, 0, 0, 1, 1, 1, 1, 2, 2])

    def test_no_edge_crosses_a_graph_boundary(self):
        graphs = [make_graph("a", n, seed=n) for n in (2, 5, 3)]
        batch = collate(graphs)
        bounds = np.cumsum([0] + [g.n_nodes for g in graphs])
        assert (np.searchsorted(bounds, batch.from_idx, "right")
                == np.searchsorted(bounds, batch.to_idx, "right")).all()


class TestSplit:
    def test_splits_are_disjoint_and_cover_everything(self):
        _, labels = make_set({"benign": 60, "dirb": 10, "dnsteal": 8})
        splits = split_graphs(labels, DataConfig(), seed=0)
        parts = [set(splits.train.tolist()), set(splits.val.tolist()), set(splits.test.tolist())]
        assert not parts[0] & parts[1] and not parts[0] & parts[2] and not parts[1] & parts[2]
        assert set().union(*parts) == set(range(len(labels)))

    def test_every_large_class_reaches_every_split(self):
        _, labels = make_set({"benign": 60, "dirb": 10, "dnsteal": 8})
        splits = split_graphs(labels, DataConfig(), seed=0)
        for name, idx in splits.as_dict().items():
            assert set(labels[idx].tolist()) == {"benign", "dirb", "dnsteal"}, name

    def test_tiny_classes_are_held_out_whole(self):
        # A class of two cannot put a graph in each of three splits; it goes to
        # test and is reported rather than producing an unusable train fold.
        _, labels = make_set({"benign": 40, "dirb": 8, "service_stop": 2})
        splits = split_graphs(labels, DataConfig(), seed=0)
        assert splits.unseen_classes == ("service_stop",)
        assert "service_stop" not in set(labels[splits.train].tolist())
        assert (labels[splits.test] == "service_stop").sum() == 2

    def test_is_deterministic_for_a_seed(self):
        _, labels = make_set({"benign": 50, "dirb": 9})
        a = split_graphs(labels, DataConfig(), seed=3)
        b = split_graphs(labels, DataConfig(), seed=3)
        c = split_graphs(labels, DataConfig(), seed=4)
        np.testing.assert_array_equal(a.train, b.train)
        assert not np.array_equal(a.train, c.train)


class TestFeatureStats:
    def test_standardises_varying_columns(self):
        graphs = [make_graph("a", 4, seed=i) for i in range(6)]
        stats = FeatureStats.fit(graphs, np.arange(6))
        stacked = np.concatenate([stats.apply(g).x for g in graphs])
        assert abs(stacked.mean()) < 1e-5
        assert abs(stacked.std() - 1.0) < 0.05

    def test_leaves_constant_columns_alone(self):
        # The regression this guards: dividing a column that never varies in
        # train by a 1e-6 epsilon turns a single held-out one-hot into 1e6 and
        # swamps every distance in the space.
        constant = EncodedGraph(
            x=np.zeros((3, NODE_DIM), np.float32),
            edge_attr=np.zeros((0, EDGE_DIM), np.float32),
            src=np.zeros(0, np.int64), dst=np.zeros(0, np.int64), y="a",
        )
        stats = FeatureStats.fit([constant], np.array([0]))
        np.testing.assert_array_equal(stats.node_std, np.ones(NODE_DIM))

        unseen = EncodedGraph(
            x=np.ones((1, NODE_DIM), np.float32),
            edge_attr=np.zeros((0, EDGE_DIM), np.float32),
            src=np.zeros(0, np.int64), dst=np.zeros(0, np.int64), y="a",
        )
        assert stats.apply(unseen).x.max() == 1.0

    def test_survives_a_round_trip(self, tmp_path):
        graphs = [make_graph("a", 3, seed=i) for i in range(4)]
        stats = FeatureStats.fit(graphs, np.arange(4))
        loaded = FeatureStats.load(stats.save(tmp_path / "stats.npz"))
        np.testing.assert_allclose(loaded.node_mean, stats.node_mean)
        np.testing.assert_allclose(loaded.edge_std, stats.edge_std)


class TestResolveGraphFile:
    def test_finds_the_pickle_in_a_run_directory(self, tmp_path):
        (tmp_path / "graphs_minimal.pkl.gz").write_bytes(b"")
        assert resolve_graph_file(tmp_path).name == "graphs_minimal.pkl.gz"

    def test_says_so_when_the_build_saved_no_graphs(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="--save-graphs"):
            resolve_graph_file(tmp_path)


class TestPooledLoading:
    """Several build runs read as one dataset."""

    @staticmethod
    def _write_run(directory, *, fingerprint: str, source_name: str, labels):
        """A minimal run directory: a graph pickle plus the report it came with."""
        import json

        from alertgraph.io import save_graphs

        directory.mkdir(parents=True, exist_ok=True)
        graphs = []
        for i, label in enumerate(labels):
            graph = toy_nx(3, label=label)
            graph.graph["graph_id"] = i
            graphs.append(graph)
        save_graphs(graphs, directory / "graphs_minimal.pkl", preset="minimal",
                    node_schema_fingerprint=fingerprint, compress=False)
        (directory / "report.json").write_text(json.dumps(
            {"dataset": {"path": f"/data/{source_name}.combined.json"}}))
        return directory

    def test_pools_runs_and_tags_each_graph_with_its_scenario(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign", "dirb"])
        self._write_run(tmp_path / "b", fingerprint="fp1", source_name="bravo",
                        labels=["benign", "benign", "dirb"])

        dataset = load_dataset([tmp_path / "a", tmp_path / "b"], DataConfig())

        assert len(dataset) == 5
        assert dataset.scenario_names == ["alpha", "bravo"]
        assert list(dataset.scenarios) == ["alpha"] * 2 + ["bravo"] * 3
        assert dataset.fingerprint == "fp1"

    def test_refuses_runs_from_different_feature_spaces(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign", "dirb"])
        self._write_run(tmp_path / "b", fingerprint="fp2", source_name="bravo",
                        labels=["benign", "dirb"])

        with pytest.raises(ValueError, match="same node feature space"):
            load_dataset([tmp_path / "a", tmp_path / "b"], DataConfig())

    def test_caps_benign_per_source_not_globally(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign"] * 5 + ["dirb"])
        self._write_run(tmp_path / "b", fingerprint="fp1", source_name="bravo",
                        labels=["benign"] * 5 + ["dirb"])

        dataset = load_dataset([tmp_path / "a", tmp_path / "b"],
                               DataConfig(max_benign=2))

        counts = dataset.scenario_label_counts()
        assert counts["alpha"]["benign"] == 2
        assert counts["bravo"]["benign"] == 2

    def test_drops_excluded_classes_from_every_source(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign", "dirb", "webshell"])
        self._write_run(tmp_path / "b", fingerprint="fp1", source_name="bravo",
                        labels=["benign", "webshell", "dirb"])

        dataset = load_dataset([tmp_path / "a", tmp_path / "b"],
                               DataConfig(exclude_classes=("webshell",)))

        assert sorted(dataset.label_counts()) == ["benign", "dirb"]
        assert len(dataset) == 4

    def test_refuses_to_exclude_a_class_that_is_not_there(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign", "dirb"])

        with pytest.raises(ValueError, match="not present.*webshel"):
            load_dataset(tmp_path / "a", DataConfig(exclude_classes=("webshel",)))

    def test_a_single_source_carries_no_scenario_label(self, tmp_path):
        self._write_run(tmp_path / "a", fingerprint="fp1", source_name="alpha",
                        labels=["benign", "dirb"])

        dataset = load_dataset(tmp_path / "a", DataConfig())

        assert dataset.scenario_names == []
        assert dataset.source.name == "graphs_minimal.pkl"


class TestScenarioName:
    def test_reads_the_dataset_path_from_the_build_report(self, tmp_path):
        import json

        (tmp_path / "report.json").write_text(json.dumps(
            {"dataset": {"path": "/data/russellmitchell.combined.json"}}))
        assert scenario_name(tmp_path) == "russellmitchell"

    def test_falls_back_to_the_directory_name(self, tmp_path):
        run = tmp_path / "20260916-1200__wilson.combined__dt10"
        run.mkdir()
        assert scenario_name(run) == "wilson"
