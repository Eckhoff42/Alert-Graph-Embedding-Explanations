import gzip
import pickle

import networkx as nx
import numpy as np
import pytest

from alertgraph.io import FORMAT, load_graphs, load_payload, save_graphs
from tests.synthetic import build, chain, to_alerts


@pytest.fixture
def graphs():
    from alertgraph.features import NodeFeatureSchema, vectorise_graphs

    records = chain(8, srcip="10.0.0.9") + chain(5, t0=9000.0, srcip="10.8.8.8", label="dirb")
    alerts = to_alerts(records)
    built, _ = build(records, max_size=100)
    schema = NodeFeatureSchema().fit(alerts)
    vectorise_graphs(built, alerts, schema)
    return built, schema


def test_roundtrip_preserves_structure_and_attributes(graphs, tmp_path):
    built, schema = graphs
    path = save_graphs(built, tmp_path / "g.pkl", preset="full",
                       node_feature_dim=schema.feature_dim)
    loaded = load_graphs(path)

    assert len(loaded) == len(built)
    for before, after in zip(built, loaded):
        assert nx.is_isomorphic(before, after)
        assert sorted(after.nodes) == sorted(before.nodes)
        assert sorted(after.edges) == sorted(before.edges)
        assert after.graph["y"] == before.graph["y"]
        assert after.graph["label_counts"] == before.graph["label_counts"]
        assert after.graph["graph_id"] == before.graph["graph_id"]
        for node in before.nodes:
            assert np.array_equal(after.nodes[node]["x"], before.nodes[node]["x"])
            assert after.nodes[node]["alert_uid"] == before.nodes[node]["alert_uid"]
        for u, v, data in before.edges(data=True):
            got = after.edges[u, v]
            assert got["matched_types"] == data["matched_types"]
            assert got["matched_values"] == data["matched_values"]
            assert got["ip_origins"] == data["ip_origins"]
            assert got["dt"] == data["dt"]
            assert np.array_equal(got["edge_attr"], data["edge_attr"])


def test_loaded_graphs_are_still_dags(graphs, tmp_path):
    built, _ = graphs
    for graph in load_graphs(save_graphs(built, tmp_path / "g.pkl")):
        assert nx.is_directed_acyclic_graph(graph)
        assert all(u < v for u, v in graph.edges())


def test_compressed_by_default_and_smaller(graphs, tmp_path):
    built, _ = graphs
    gz = save_graphs(built, tmp_path / "a.pkl", compress=True)
    raw = save_graphs(built, tmp_path / "b.pkl", compress=False)
    assert gz.name == "a.pkl.gz" and raw.name == "b.pkl"
    assert gz.stat().st_size < raw.stat().st_size
    assert len(load_graphs(gz)) == len(load_graphs(raw)) == len(built)


def test_gz_suffix_not_doubled(graphs, tmp_path):
    built, _ = graphs
    assert save_graphs(built, tmp_path / "a.pkl.gz", compress=True).name == "a.pkl.gz"


def test_payload_carries_metadata(graphs, tmp_path):
    built, schema = graphs
    path = save_graphs(built, tmp_path / "g.pkl", preset="minimal",
                       config={"time_cutoff": 30.0},
                       node_feature_dim=schema.feature_dim,
                       node_feature_layout=schema.describe())
    payload = load_payload(path)
    assert payload["format"] == FORMAT
    assert payload["preset"] == "minimal"
    assert payload["config"]["time_cutoff"] == 30.0
    assert payload["node_feature_dim"] == schema.feature_dim
    assert payload["n_graphs"] == len(built)
    assert sum(s["width"] for s in payload["node_feature_layout"]) == schema.feature_dim


def test_empty_graph_list_roundtrips(tmp_path):
    assert load_graphs(save_graphs([], tmp_path / "g.pkl")) == []


def test_rejects_a_foreign_pickle(tmp_path):
    path = tmp_path / "junk.pkl.gz"
    with gzip.open(path, "wb") as handle:
        pickle.dump({"hello": "world"}, handle)
    with pytest.raises(ValueError, match="not an alertgraph graph file"):
        load_graphs(path)


def test_rejects_a_future_version(graphs, tmp_path):
    built, _ = graphs
    path = tmp_path / "g.pkl.gz"
    with gzip.open(path, "wb") as handle:
        pickle.dump({"format": FORMAT, "version": 99, "graphs": built}, handle)
    with pytest.raises(ValueError, match="format version 99"):
        load_graphs(path)


# --- CLI / pipeline integration -------------------------------------------
def test_cli_save_graphs_writes_one_file_per_preset(tmp_path):
    import json

    from alertgraph.cli import main
    from tests.synthetic import chain as make_chain

    dataset = tmp_path / "alerts.json"
    dataset.write_text("\n".join(json.dumps(r) for r in make_chain(10, srcip="10.0.0.9")))
    root = tmp_path / "r"
    assert main(["build", str(dataset), "--out", str(root), "--no-plots",
                 "--max-size", "100", "--save-graphs", "--quiet"]) == 0
    run_dir = next(p for p in root.iterdir() if p.is_dir())
    for preset in ("minimal", "full"):
        path = run_dir / f"graphs_{preset}.pkl.gz"
        assert path.exists()
        loaded = load_graphs(path)
        assert loaded and all(isinstance(g, nx.DiGraph) for g in loaded)
        assert load_payload(path)["preset"] == preset


def test_graphs_not_saved_by_default(tmp_path):
    import json

    from alertgraph.cli import main
    from tests.synthetic import chain as make_chain

    dataset = tmp_path / "alerts.json"
    dataset.write_text("\n".join(json.dumps(r) for r in make_chain(10, srcip="10.0.0.9")))
    root = tmp_path / "r"
    assert main(["build", str(dataset), "--out", str(root), "--no-plots", "--quiet"]) == 0
    run_dir = next(p for p in root.iterdir() if p.is_dir())
    assert not list(run_dir.glob("*.pkl*"))


def test_no_compress_flag(tmp_path):
    import json

    from alertgraph.cli import main
    from tests.synthetic import chain as make_chain

    dataset = tmp_path / "alerts.json"
    dataset.write_text("\n".join(json.dumps(r) for r in make_chain(10, srcip="10.0.0.9")))
    root = tmp_path / "r"
    assert main(["build", str(dataset), "--out", str(root), "--no-plots", "--quiet",
                 "--max-size", "100", "--save-graphs", "--no-compress"]) == 0
    run_dir = next(p for p in root.iterdir() if p.is_dir())
    assert (run_dir / "graphs_minimal.pkl").exists()
    assert not (run_dir / "graphs_minimal.pkl.gz").exists()
