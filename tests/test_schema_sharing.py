"""Node vectors from different runs must live in one feature space."""

import json

import numpy as np
import pytest

from alertgraph.cli import main
from alertgraph.features import NodeFeatureSchema
from alertgraph.io import check_compatible, load_payload
from tests.synthetic import chain, to_alerts, wazuh


def write(records, path):
    path.write_text("\n".join(json.dumps(r) for r in records))
    return path


@pytest.fixture
def two_datasets(tmp_path):
    """Two files with partly disjoint alert names -- the real situation."""
    a = write([wazuh(float(i), srcip="10.0.0.9", description=f"rule-A{i % 4}")
               for i in range(12)], tmp_path / "a.json")
    b = write([wazuh(float(i), srcip="10.0.0.9", description=f"rule-B{i % 7}")
               for i in range(12)], tmp_path / "b.json")
    return a, b


# --- schema persistence ---------------------------------------------------
def test_schema_roundtrips_through_json(tmp_path):
    schema = NodeFeatureSchema().fit(to_alerts(chain(6)))
    path = schema.save(tmp_path / "s.json")
    loaded = NodeFeatureSchema.load(path)
    assert loaded.feature_dim == schema.feature_dim
    assert loaded.fingerprint == schema.fingerprint
    alert = to_alerts(chain(1))[0]
    assert np.array_equal(loaded.encode(alert), schema.encode(alert))


def test_fingerprint_differs_when_vocabularies_differ():
    a = NodeFeatureSchema().fit(to_alerts([wazuh(1.0, description="X")]))
    b = NodeFeatureSchema().fit(to_alerts([wazuh(1.0, description="Y")]))
    assert a.feature_dim == b.feature_dim      # same width...
    assert a.fingerprint != b.fingerprint      # ...different meaning


def test_partial_fit_matches_a_single_fit():
    records = chain(6) + chain(6, t0=500.0, srcip="10.1.1.1")
    alerts = to_alerts(records)
    one = NodeFeatureSchema().fit(alerts)
    streamed = NodeFeatureSchema()
    streamed.partial_fit(alerts[:6]).partial_fit(alerts[6:]).finalize()
    assert streamed.fingerprint == one.fingerprint


def test_load_rejects_foreign_or_future_payloads(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError, match="not an alertgraph node schema"):
        NodeFeatureSchema.load(path)
    path.write_text(json.dumps({"format": "alertgraph-node-schema", "version": 99}))
    with pytest.raises(ValueError, match="unsupported schema version"):
        NodeFeatureSchema.load(path)


# --- fit-schema CLI -------------------------------------------------------
def test_fit_schema_spans_every_dataset(two_datasets, tmp_path, capsys):
    a, b = two_datasets
    out = tmp_path / "shared.json"
    assert main(["fit-schema", str(a), str(b), "-o", str(out), "--quiet"]) == 0
    schema = NodeFeatureSchema.load(out)
    names = set(schema.name_vocab.values)
    assert {"rule-A0", "rule-B0"} <= names       # both files represented
    assert schema.fitted_on == [str(a), str(b)]
    assert "fingerprint" in capsys.readouterr().out


def test_fit_schema_missing_file_exits_2(tmp_path):
    assert main(["fit-schema", str(tmp_path / "nope.json"), "-o",
                 str(tmp_path / "s.json"), "--quiet"]) == 2


# --- the actual fix -------------------------------------------------------
def test_runs_without_a_shared_schema_are_incompatible(two_datasets, tmp_path):
    a, b = two_datasets
    paths = []
    for i, ds in enumerate((a, b)):
        root = tmp_path / f"r{i}"
        assert main(["build", str(ds), "--out", str(root), "--preset", "minimal",
                     "--save-graphs", "--no-plots", "--quiet", "--run-name", "x"]) == 0
        paths.append(root / "x" / "graphs_minimal.pkl.gz")
    with pytest.raises(ValueError, match="do not share a node feature space"):
        check_compatible(paths)


def test_shared_schema_makes_runs_compatible(two_datasets, tmp_path):
    a, b = two_datasets
    shared = tmp_path / "shared.json"
    assert main(["fit-schema", str(a), str(b), "-o", str(shared), "--quiet"]) == 0

    paths = []
    for i, ds in enumerate((a, b)):
        root = tmp_path / f"r{i}"
        assert main(["build", str(ds), "--out", str(root), "--preset", "minimal",
                     "--node-schema", str(shared), "--save-graphs", "--no-plots",
                     "--quiet", "--run-name", "x"]) == 0
        paths.append(root / "x" / "graphs_minimal.pkl.gz")

    fingerprint = check_compatible(paths)
    dims = {load_payload(p)["node_feature_dim"] for p in paths}
    assert len(dims) == 1
    assert fingerprint == NodeFeatureSchema.load(shared).fingerprint


def test_same_alert_encodes_identically_under_a_shared_schema(two_datasets, tmp_path):
    a, b = two_datasets
    shared = tmp_path / "shared.json"
    main(["fit-schema", str(a), str(b), "-o", str(shared), "--quiet"])
    schema = NodeFeatureSchema.load(shared)
    probe = to_alerts([wazuh(1.0, srcip="10.0.0.9", description="rule-B3")])[0]
    # Encoding depends only on the schema, not on which file is being built.
    assert np.array_equal(schema.encode(probe), NodeFeatureSchema.load(shared).encode(probe))


def test_unseen_values_fall_into_the_oov_bucket(two_datasets, tmp_path):
    a, _ = two_datasets
    only_a = tmp_path / "s.json"
    main(["fit-schema", str(a), "-o", str(only_a), "--quiet"])
    schema = NodeFeatureSchema.load(only_a)
    seg = next(s for s in schema.layout if s.name == "name")
    unseen = to_alerts([wazuh(1.0, description="never-seen")])[0]
    block = schema.encode(unseen)[seg.offset: seg.offset + seg.width]
    assert block[-1] == 1.0 and block[:-1].sum() == 0.0


def test_report_records_the_fingerprint(two_datasets, tmp_path):
    a, _ = two_datasets
    shared = tmp_path / "s.json"
    main(["fit-schema", str(a), "-o", str(shared), "--quiet"])
    root = tmp_path / "r"
    main(["build", str(a), "--out", str(root), "--preset", "minimal", "--no-plots",
          "--quiet", "--node-schema", str(shared), "--run-name", "x"])
    report = json.loads((root / "x" / "report.json").read_text())
    assert report["node_schema_fingerprint"] == NodeFeatureSchema.load(shared).fingerprint
    assert report["node_schema_fitted_on"] == [str(a)]


def test_bad_schema_path_exits_2(two_datasets, tmp_path):
    a, _ = two_datasets
    assert main(["build", str(a), "--out", str(tmp_path / "r"), "--no-plots", "--quiet",
                 "--node-schema", str(tmp_path / "missing.json")]) == 2
