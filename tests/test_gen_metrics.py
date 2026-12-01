"""The two metrics that were rewritten for scale, against the plain versions.

`retrieval_metrics` and `geometry_metrics` used to be written the obvious way --
rank every row, slice a block per class pair -- and were rewritten when holding
whole scenarios out made the held-out split tens of thousands of graphs instead
of a few hundred, where both forms allocate gigabytes.

The rewrites are supposed to be exactly the same arithmetic, so these tests pin
them against the straightforward implementations rather than against recorded
numbers. If a rewrite ever drifts, the difference shows up here as a value, not
as a plausible-looking metric on a dashboard.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from alertgraph.gen.evaluate import (  # noqa: E402
    BENIGN,
    _average_precision,
    geometry_metrics,
    pairwise_distances,
    retrieval_metrics,
)

CLASSES = ["benign", "dirb", "cracking", "wpscan", "dnsteal", "privilege_escalation"]
WEIGHTS = [0.6, 0.1, 0.1, 0.06, 0.1, 0.04]


def sample(rng, low=8, high=120, dim=7):
    n = int(rng.integers(low, high))
    return (
        rng.normal(0, 1, (n, dim)),
        np.asarray(rng.choice(CLASSES, n, p=WEIGHTS)),
    )


def rank_every_row(embeddings, labels, ks=(1, 5), macro_exclude=frozenset()):
    """`retrieval_metrics` as it read before: rank all rows, carry label strings."""
    distances = pairwise_distances(embeddings)
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")[:, :-1]
    neighbour_labels = labels[order]

    per_class = {}
    for label in sorted(set(labels.tolist())):
        if label == BENIGN:
            continue
        rows = np.flatnonzero(labels == label)
        n_relevant = len(rows) - 1
        if n_relevant < 1:
            per_class[label] = {"n_queries": int(len(rows)), "n_relevant": 0}
            continue
        hits = neighbour_labels[rows] == label
        entry = {"n_queries": int(len(rows)), "n_relevant": int(n_relevant)}
        for k in ks:
            entry[f"p_at_{k}"] = float(hits[:, :k].mean())
        entry["map"] = float(np.mean([_average_precision(r) for r in hits]))
        per_class[label] = entry

    scored = {k: v for k, v in per_class.items()
              if v.get("n_relevant", 0) >= 1 and k not in macro_exclude}
    macro = {}
    if scored:
        for key in [f"p_at_{k}" for k in ks] + ["map"]:
            macro[f"macro_{key}"] = float(np.mean([v[key] for v in scored.values()]))
    macro["n_classes_scored"] = len(scored)
    macro["classes_scored"] = sorted(scored)
    return {"per_class": per_class, **macro}


def block_per_class_pair(embeddings, labels):
    """`geometry_metrics`' distance matrix as it read before: one block per pair."""
    classes = sorted(set(labels.tolist()))
    distances = pairwise_distances(embeddings)
    matrix = np.full((len(classes), len(classes)), np.nan)
    for i, a in enumerate(classes):
        rows = labels == a
        for j, b in enumerate(classes):
            cols = labels == b
            block = distances[np.ix_(rows, cols)]
            if a == b:
                if block.shape[0] < 2:
                    continue
                block = block[~np.eye(block.shape[0], dtype=bool)]
            matrix[i, j] = float(block.mean()) if block.size else np.nan
    return matrix


class TestRetrievalRewrite:
    @pytest.mark.parametrize("trial", range(8))
    def test_matches_ranking_every_row(self, trial):
        rng = np.random.default_rng(100 + trial)
        embeddings, labels = sample(rng)
        exclude = frozenset(["wpscan"]) if trial % 2 else frozenset()

        got = retrieval_metrics(embeddings, labels, macro_exclude=exclude)
        want = rank_every_row(embeddings, labels, macro_exclude=exclude)

        assert got.keys() == want.keys()
        assert got["per_class"].keys() == want["per_class"].keys()
        for cls, entry in want["per_class"].items():
            for field, value in entry.items():
                np.testing.assert_allclose(got["per_class"][cls][field], value,
                                           rtol=1e-12, err_msg=f"{cls}.{field}")
        for key, value in want.items():
            if key == "per_class":
                continue
            if isinstance(value, float):
                np.testing.assert_allclose(got[key], value, rtol=1e-12, err_msg=key)
            else:
                assert got[key] == value, key

    def test_survives_a_split_with_no_attacks(self):
        rng = np.random.default_rng(7)
        labels = np.full(12, BENIGN)
        out = retrieval_metrics(rng.normal(0, 1, (12, 4)), labels)
        assert out["per_class"] == {}
        assert out["n_classes_scored"] == 0


class TestGeometryRewrite:
    @pytest.mark.parametrize("trial", range(8))
    def test_matches_slicing_a_block_per_class_pair(self, trial):
        rng = np.random.default_rng(200 + trial)
        embeddings, labels = sample(rng)

        got = np.asarray(geometry_metrics(embeddings, labels)["distance_matrix"], float)
        want = block_per_class_pair(embeddings, labels)

        # `nan` means "undefined", and has to stay undefined in the same cells.
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)],
                                   rtol=1e-9, atol=1e-9)

    def test_a_class_of_one_has_no_self_distance(self):
        embeddings = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        labels = np.asarray(["benign", "benign", "dirb"])
        matrix = np.asarray(
            geometry_metrics(embeddings, labels)["distance_matrix"], float)
        classes = geometry_metrics(embeddings, labels)["classes"]
        assert np.isnan(matrix[classes.index("dirb"), classes.index("dirb")])
        assert not np.isnan(matrix[classes.index("benign"), classes.index("benign")])
