import numpy as np
import pytest

from alertgraph.config import PROPERTY_TYPES, FeatureConfig
from alertgraph.features import (
    EDGE_DIM,
    NodeFeatureSchema,
    Vocabulary,
    encode_edge,
    edge_layout,
)
from tests.synthetic import aminer, to_alerts, wazuh


def fit(records):
    alerts = to_alerts(records)
    return NodeFeatureSchema().fit(alerts), alerts


def test_layout_offsets_are_contiguous():
    schema, _ = fit([wazuh(1.0)])
    offset = 0
    for segment in schema.layout:
        assert segment.offset == offset
        offset += segment.width
    assert offset == schema.feature_dim


def test_wazuh_and_aminer_share_one_dimension():
    schema, alerts = fit([wazuh(1.0), aminer(2.0, raw="hello")])
    vectors = [schema.encode(a) for a in alerts]
    assert vectors[0].shape == vectors[1].shape == (schema.feature_dim,)


def test_onehot_segments_sum_to_at_most_one():
    schema, alerts = fit([wazuh(1.0, data={"dest_port": "443"})])
    vec = schema.encode(alerts[0])
    for segment in schema.layout:
        if segment.kind == "onehot":
            block = vec[segment.offset : segment.offset + segment.width]
            assert block.sum() <= 1.0


def test_oov_bucket_set_for_unseen_value():
    schema, _ = fit([wazuh(1.0, description="A"), wazuh(2.0, description="B")])
    unseen = to_alerts([wazuh(3.0, description="C")])[0]
    seg = next(s for s in schema.layout if s.name == "name")
    block = schema.encode(unseen)[seg.offset : seg.offset + seg.width]
    assert block[-1] == 1.0 and block[:-1].sum() == 0.0


def test_oov_zero_mode_leaves_segment_empty():
    alerts = to_alerts([wazuh(1.0, description="A")])
    schema = NodeFeatureSchema(FeatureConfig(oov_mode="zero")).fit(alerts)
    unseen = to_alerts([wazuh(2.0, description="Z")])[0]
    seg = next(s for s in schema.layout if s.name == "name")
    block = schema.encode(unseen)[seg.offset : seg.offset + seg.width]
    assert block.sum() == 0.0


def test_vocabulary_is_order_independent():
    a = Vocabulary("v", max_size=10).fit(["x", "y", "y", "z"])
    b = Vocabulary("v", max_size=10).fit(["z", "y", "x", "y"])
    assert a.values == b.values == ("y", "x", "z")


def test_vocabulary_truncates_by_frequency():
    vocab = Vocabulary("v", max_size=2).fit(["a"] * 3 + ["b"] * 2 + ["c"])
    assert vocab.values == ("a", "b")
    assert vocab.index("c") == 2  # OOV bucket


def test_port_none_other_and_known_buckets_are_distinct():
    schema, _ = fit([wazuh(1.0)])
    seg = next(s for s in schema.layout if s.name == "dest_port")

    def block(record):
        alert = to_alerts([record])[0]
        return schema.encode(alert)[seg.offset : seg.offset + seg.width]

    known = block(wazuh(1.0, data={"dest_port": "443"}))
    other = block(wazuh(1.0, data={"dest_port": "34567"}))
    none = block(wazuh(1.0))
    assert known.argmax() != other.argmax() != none.argmax()
    assert known.argmax() != none.argmax()


def test_rule_level_scaling_and_clipping():
    schema, _ = fit([wazuh(1.0)])
    seg = next(s for s in schema.layout if s.name == "rule_level")
    record = wazuh(1.0)
    record["rule"]["level"] = 15
    assert schema.encode(to_alerts([record])[0])[seg.offset] == pytest.approx(1.0)
    record["rule"]["level"] = 30
    assert schema.encode(to_alerts([record])[0])[seg.offset] == pytest.approx(1.0)


def test_label_never_enters_the_node_vector():
    schema, _ = fit([wazuh(1.0, label="benign")])
    benign = schema.encode(to_alerts([wazuh(5.0, label="benign", uid="x")])[0])
    attack = schema.encode(to_alerts([wazuh(5.0, label="dirb", uid="x")])[0])
    assert np.array_equal(benign, attack)


def test_no_nan_or_inf():
    records = [wazuh(float(i), srcip=f"10.0.0.{i}", full_log="user=<u> session=<s1234>")
               for i in range(50)]
    records += [aminer(float(i), raw="Jan 24 03:56:47 h sshd[1]: from 10.0.0.1")
                for i in range(50)]
    schema, alerts = fit(records)
    matrix = np.stack([schema.encode(a) for a in alerts])
    assert np.isfinite(matrix).all()


# --- edge vectors ---------------------------------------------------------
def test_edge_dim_is_fixed_and_preset_independent():
    assert EDGE_DIM == len(PROPERTY_TYPES) + 2 + 2
    assert sum(s.width for s in edge_layout()) == EDGE_DIM


@pytest.mark.parametrize("ptype", PROPERTY_TYPES)
def test_edge_type_multihot_positions(ptype):
    vec = encode_edge({"matched_types": frozenset({ptype})})
    assert vec[PROPERTY_TYPES.index(ptype)] == 1.0
    assert vec[: len(PROPERTY_TYPES)].sum() == 1.0


def test_edge_ip_origin_flags_and_scalars():
    vec = encode_edge({
        "matched_types": frozenset({"ip"}),
        "ip_origins": frozenset({"agent", "src_dest"}),
        "dt": np.e - 1,
        "n_shared_values": 2,
    })
    base = len(PROPERTY_TYPES)
    assert vec[base] == 1.0 and vec[base + 1] == 1.0
    assert vec[base + 2] == pytest.approx(1.0, abs=1e-6)
    assert vec[base + 3] == pytest.approx(np.log1p(2))


def test_edge_vector_handles_missing_keys():
    assert np.isfinite(encode_edge({})).all()


def test_vectors_attached_to_graphs():
    from alertgraph.features import vectorise_graphs
    from tests.synthetic import build, chain

    graphs, _ = build(chain(4), max_size=100)
    alerts = to_alerts(chain(4))
    schema = NodeFeatureSchema().fit(alerts)
    vectorise_graphs(graphs, alerts, schema)
    graph = graphs[0]
    assert graph.nodes[0]["x"].shape == (schema.feature_dim,)
    assert graph.edges[0, 1]["edge_attr"].shape == (EDGE_DIM,)
    assert graph.graph["edge_dim"] == EDGE_DIM


def test_schema_to_dict_roundtrips_shape():
    schema, _ = fit([wazuh(1.0)])
    payload = schema.to_dict()
    assert payload["feature_dim"] == schema.feature_dim
    assert sum(s["width"] for s in payload["layout"]) == schema.feature_dim
