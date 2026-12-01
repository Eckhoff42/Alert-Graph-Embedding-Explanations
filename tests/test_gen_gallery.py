"""Matching a held-out graph against the labelled training corpus.

This is the question the model exists for -- embed an incoming graph, look it
up among the training graphs, read the answer off their known labels -- so the
tests are about the lookup being *the same lookup* however it is sliced: over
one chunk or twenty, restricted to one scenario or not, and read as retrieval
or as classification.

The chunked scan is pinned against the obvious full-matrix implementation, in
the style of `test_gen_metrics.py`: if the fast form ever drifts, the
difference shows up here as a value rather than as a plausible number on a
dashboard.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from alertgraph.gen.evaluate import (  # noqa: E402
    BENIGN,
    GALLERY_MIN_SUPPORT,
    _average_precision,
    gallery_detection_metrics,
    gallery_knn_metrics,
    gallery_metrics,
    gallery_retrieval_metrics,
    gallery_scan,
    pairwise_distances,
)

CLASSES = ["benign", "dirb", "cracking", "dnsteal", "wpscan"]
WEIGHTS = [0.6, 0.12, 0.12, 0.12, 0.04]
DIM = 5


def corpus(rng, n_train=180, n_test=90, spread=1.0):
    """Train and test drawn around the *same* class centres."""
    centres = {c: rng.normal(0, 3, DIM) for c in CLASSES}

    def draw(n):
        labels = np.asarray(rng.choice(CLASSES, n, p=WEIGHTS))
        rows = np.stack([centres[c] + rng.normal(0, spread, DIM) for c in labels])
        return rows.astype(np.float32), labels

    return draw(n_train), draw(n_test)


def rank_the_whole_matrix(test_embeddings, test_labels, train_embeddings,
                          train_labels, *, ks=(1, 5), macro_exclude=frozenset()):
    """`gallery_retrieval_metrics` written the obvious way: one big argsort."""
    distances = pairwise_distances(np.asarray(test_embeddings, np.float64),
                                   np.asarray(train_embeddings, np.float64))
    order = np.argsort(distances, axis=1, kind="stable")
    neighbours = np.asarray(train_labels)[order]
    counts = {c: int((np.asarray(train_labels) == c).sum())
              for c in set(np.asarray(train_labels).tolist())}

    per_class = {}
    for label in sorted(set(np.asarray(test_labels).tolist())):
        if label == BENIGN:
            continue
        rows = np.flatnonzero(np.asarray(test_labels) == label)
        n_gallery = counts.get(label, 0)
        entry = {"n_queries": int(len(rows)), "n_gallery": n_gallery,
                 "n_relevant": n_gallery, "in_gallery": bool(n_gallery)}
        if n_gallery:
            hits = neighbours[rows] == label
            for k in ks:
                entry[f"p_at_{k}"] = float(hits[:, :k].mean())
            entry["map"] = float(np.mean([_average_precision(r) for r in hits]))
        per_class[label] = entry

    scored = {k: v for k, v in per_class.items()
              if v["n_relevant"] >= 1 and k not in macro_exclude}
    macro = {}
    if scored:
        for key in [f"p_at_{k}" for k in ks] + ["map"]:
            macro[f"macro_{key}"] = float(np.mean([v[key] for v in scored.values()]))
    macro["n_classes_scored"] = len(scored)
    macro["classes_scored"] = sorted(scored)
    return {"per_class": per_class, **macro}


def assert_same(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    assert got["per_class"].keys() == want["per_class"].keys()
    for cls, entry in want["per_class"].items():
        for field, value in entry.items():
            if isinstance(value, float):
                np.testing.assert_allclose(got["per_class"][cls][field], value,
                                           rtol=1e-12, err_msg=f"{cls}.{field}")
            else:
                assert got["per_class"][cls][field] == value, f"{cls}.{field}"
    for key, value in want.items():
        if key == "per_class":
            continue
        if isinstance(value, float):
            np.testing.assert_allclose(got[key], value, rtol=1e-12, err_msg=key)
        else:
            assert got[key] == value, key


class TestScanMatchesTheObviousForm:
    @pytest.mark.parametrize("trial", range(6))
    def test_retrieval_matches_one_big_argsort(self, trial):
        rng = np.random.default_rng(300 + trial)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        exclude = frozenset(["wpscan"]) if trial % 2 else frozenset()

        scan = gallery_scan(test_e, test_l, train_e, train_l)
        got = gallery_retrieval_metrics(test_l, scan=scan, macro_exclude=exclude)
        want = rank_the_whole_matrix(test_e, test_l, train_e, train_l,
                                     macro_exclude=exclude)
        assert_same(got, want)

    @pytest.mark.parametrize("chunk", [1, 7, 64, 10_000])
    def test_the_chunk_size_changes_nothing(self, chunk):
        rng = np.random.default_rng(17)
        (train_e, train_l), (test_e, test_l) = corpus(rng)

        reference = gallery_scan(test_e, test_l, train_e, train_l, chunk=512)
        scan = gallery_scan(test_e, test_l, train_e, train_l, chunk=chunk)

        np.testing.assert_array_equal(scan.topk_index, reference.topk_index)
        np.testing.assert_allclose(scan.topk_distance, reference.topk_distance, rtol=1e-12)
        np.testing.assert_allclose(scan.nearest_per_class, reference.nearest_per_class,
                                   rtol=1e-12)
        np.testing.assert_allclose(scan.query_ap, reference.query_ap, rtol=1e-12)
        for k in reference.predicted:
            np.testing.assert_array_equal(scan.predicted[k], reference.predicted[k])

    def test_the_nearest_neighbour_index_points_at_the_graph_it_names(self):
        """`gallery.npz` is written unsorted; the scan sorts it internally.

        An index left in the sorted frame would address a different training
        graph -- silently, and with an entirely plausible-looking distance.
        """
        rng = np.random.default_rng(23)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        scan = gallery_scan(test_e, test_l, train_e, train_l)

        assert (train_l[scan.topk_index[:, 0]] == scan.predicted[1]).all()
        # And the distances really are to those rows.
        direct = np.asarray([
            float(((test_e[i].astype(np.float64)
                    - train_e[scan.topk_index[i, 0]].astype(np.float64)) ** 2).sum())
            for i in range(len(test_e))])
        np.testing.assert_allclose(scan.topk_distance[:, 0], direct, rtol=1e-10)

    def test_the_neighbours_come_back_in_distance_order(self):
        rng = np.random.default_rng(29)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        scan = gallery_scan(test_e, test_l, train_e, train_l)
        assert (np.diff(scan.topk_distance, axis=1) >= -1e-9).all()


class TestRetrievalAndClassificationAgree:
    def test_one_nn_recall_is_precision_at_one(self):
        """Two derivations of one number, so they are pinned to each other.

        Per-class recall at k=1 and retrieval P@1 are the same quantity -- the
        share of a class's held-out graphs whose nearest training graph carries
        that class. Computed separately they would eventually part ways on a
        tie-break, and the difference would be invisible.
        """
        rng = np.random.default_rng(41)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        scan = gallery_scan(test_e, test_l, train_e, train_l)

        retrieval = gallery_retrieval_metrics(test_l, scan=scan)["per_class"]
        knn = gallery_knn_metrics(test_l, scan=scan)["variants"]["knn1"]["per_class"]

        checked = 0
        for cls, entry in retrieval.items():
            if not entry["in_gallery"]:
                continue
            np.testing.assert_allclose(entry["p_at_1"], knn[cls]["recall"], rtol=1e-12)
            checked += 1
        assert checked >= 3


class TestItMeasuresWhatItClaims:
    def test_a_corpus_that_matches_is_retrieved(self):
        rng = np.random.default_rng(5)
        (train_e, train_l), (test_e, test_l) = corpus(rng, spread=0.05)
        block, _ = gallery_metrics(test_e, test_l, train_e, train_l)

        assert block["retrieval"]["macro_map"] > 0.99
        assert block["retrieval"]["macro_p_at_1"] == 1.0
        assert block["knn"]["attack_macro_f1"] > 0.99
        assert block["detection"]["macro_average_precision"] > 0.99

    def test_shuffled_corpus_labels_collapse_to_the_base_rate(self):
        """The control: same geometry, labels that mean nothing."""
        rng = np.random.default_rng(6)
        (train_e, train_l), (test_e, test_l) = corpus(rng, spread=0.05)
        shuffled = train_l.copy()
        rng.shuffle(shuffled)

        block, _ = gallery_metrics(test_e, test_l, train_e, shuffled)
        # Every class is drawn at ~12%, so chance retrieval is about that.
        assert block["retrieval"]["macro_map"] < 0.35
        assert block["detection"]["macro_average_precision"] < 0.35


class TestClassesOnOneSideOnly:
    def test_a_class_absent_from_the_corpus_is_undetectable_not_zero(self):
        rng = np.random.default_rng(7)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        keep = train_l != "dnsteal"

        block, _ = gallery_metrics(test_e, test_l, train_e[keep], train_l[keep])
        entry = block["retrieval"]["per_class"]["dnsteal"]

        assert entry["in_gallery"] is False
        assert entry["n_relevant"] == 0
        assert "map" not in entry and "p_at_1" not in entry
        assert "dnsteal" not in block["retrieval"]["classes_scored"]
        assert block["classes_missing_from_gallery"] == ["dnsteal"]
        assert "dnsteal" not in block["detection"]["per_class"]

    def test_a_class_absent_from_the_test_split_still_absorbs_predictions(self):
        rng = np.random.default_rng(8)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        keep = test_l != "dirb"

        block, _ = gallery_metrics(test_e[keep], test_l[keep], train_e, train_l)

        assert "dirb" in block["knn"]["classes"]
        assert block["knn"]["per_class"]["dirb"]["support"] == 0
        detection = block["detection"]["per_class"]["dirb"]
        assert detection["n_positive"] == 0
        assert detection["scored"] is False
        assert detection["average_precision"] != detection["average_precision"]  # nan
        assert "dirb" not in block["detection"]["classes_scored"]


class TestMacroHygiene:
    def test_macro_exclude_drops_a_class_from_every_average(self):
        rng = np.random.default_rng(9)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        block, _ = gallery_metrics(test_e, test_l, train_e, train_l,
                                   macro_exclude=frozenset(["dirb"]))

        assert "dirb" not in block["retrieval"]["classes_scored"]
        assert "dirb" not in block["detection"]["classes_scored"]
        # The per-class entry survives: it is excluded from the average, not hidden.
        assert "dirb" in block["retrieval"]["per_class"]
        assert "dirb" in block["detection"]["per_class"]

    def test_a_class_with_too_few_held_out_graphs_is_not_scored(self):
        """An AP over one positive is the rank of one graph, not a measurement."""
        rng = np.random.default_rng(10)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        # Leave exactly two wpscan graphs in the held-out split.
        rows = np.concatenate([
            np.flatnonzero(test_l != "wpscan"),
            np.flatnonzero(test_l == "wpscan")[:2],
        ])
        block, _ = gallery_metrics(test_e[rows], test_l[rows], train_e, train_l)

        entry = block["detection"]["per_class"]["wpscan"]
        assert entry["n_positive"] == 2 < GALLERY_MIN_SUPPORT
        assert entry["scored"] is False
        # Still computed, so a reader can look -- just not averaged in.
        assert entry["average_precision"] == entry["average_precision"]
        assert "wpscan" not in block["detection"]["classes_scored"]


class TestRestrictingTheQueries:
    def test_take_matches_a_scan_built_from_those_rows_alone(self):
        """What lets one held-out file be scored against the whole corpus."""
        rng = np.random.default_rng(11)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        rows = np.flatnonzero(np.arange(len(test_l)) % 3 == 0)

        taken = gallery_scan(test_e, test_l, train_e, train_l).take(rows)
        direct = gallery_scan(test_e[rows], test_l[rows], train_e, train_l)

        np.testing.assert_array_equal(taken.query_rows, direct.query_rows)
        np.testing.assert_allclose(taken.query_ap, direct.query_ap, rtol=1e-12)
        np.testing.assert_array_equal(taken.predicted[1], direct.predicted[1])
        np.testing.assert_allclose(taken.nearest_per_class, direct.nearest_per_class,
                                   rtol=1e-12)
        assert_same(gallery_retrieval_metrics(test_l[rows], scan=taken),
                    gallery_retrieval_metrics(test_l[rows], scan=direct))


class TestDegenerateInputs:
    def test_an_empty_corpus_is_unavailable_rather_than_an_error(self):
        rng = np.random.default_rng(12)
        (_, _), (test_e, test_l) = corpus(rng)
        empty = np.zeros((0, DIM), np.float32)
        block, scan = gallery_metrics(test_e, test_l, empty, np.asarray([], dtype="<U8"))
        assert block == {"available": False, "split_kind": "by_graph"}
        assert scan is None

    def test_a_corpus_of_one_graph_still_scores(self):
        rng = np.random.default_rng(13)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        one = np.flatnonzero(train_l == "dirb")[:1]
        block, _ = gallery_metrics(test_e, test_l, train_e[one], train_l[one])
        assert block["available"] is True
        assert block["n_reference"] == 1
        # Everything is predicted dirb, so recall is 1 and precision is tiny.
        assert block["knn"]["per_class"]["dirb"]["recall"] == 1.0

    def test_a_split_with_no_attacks_has_nothing_to_retrieve(self):
        rng = np.random.default_rng(14)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        benign = np.flatnonzero(test_l == BENIGN)
        block, _ = gallery_metrics(test_e[benign], test_l[benign], train_e, train_l)
        assert block["retrieval"]["per_class"] == {}
        assert block["retrieval"]["n_classes_scored"] == 0
        assert block["detection"]["classes_scored"] == []


class TestJsonSafety:
    def test_every_value_survives_a_strict_json_dump(self):
        """NaN is legitimate here; `np.bool_` and `np.float32` are not.

        `_json_safe` converts numpy floats and ints but has no case for
        `np.bool_`, so a `scored` flag left as one would make report.json
        unwritable -- and only on the runs that happen to have an unscored
        class.
        """
        import json

        from alertgraph.gen.runner import _json_safe

        rng = np.random.default_rng(15)
        (train_e, train_l), (test_e, test_l) = corpus(rng)
        block, _ = gallery_metrics(test_e, test_l, train_e, train_l)

        text = json.dumps(_json_safe(block), sort_keys=True)
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text, parse_constant=_reject)


def _reject(token: str):
    raise AssertionError(f"non-JSON constant {token!r}")
