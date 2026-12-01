"""Per-class kNN neighbourhoods: calibration, scoring, and shapes."""

from __future__ import annotations

import numpy as np
import pytest

from alertgraph.gen.neighbourhood import (
    Neighbourhoods,
    membership,
    validate,
    zone,
)

D = 16


def blob(rng, n: int, centre: float = 0.0, scale=None) -> np.ndarray:
    scale = np.linspace(0.2, 2.0, D) if scale is None else scale
    return centre + rng.normal(size=(n, D)) * scale


def corpus(seed: int = 0, n: int = 400):
    rng = np.random.default_rng(seed)
    x = np.vstack([blob(rng, n, 0.0), blob(rng, n, 20.0), blob(rng, 3, -20.0),
                   blob(rng, 50, 40.0)])
    labels = np.asarray(["a"] * n + ["b"] * n + ["tiny"] * 3 + ["benign"] * 50)
    return x, labels


def test_zones():
    assert zone(0.5, 0.5) == "inside"
    assert zone(1.0, 0.5) == "inside"
    assert zone(1.3, 0.5) == "fringe"
    assert zone(1.5, 0.5) == "fringe"
    assert zone(1.51, 0.5) == "outside"


def test_held_out_coverage_is_about_q():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels, q=0.9)
    rng = np.random.default_rng(99)
    fresh = blob(rng, 2000, 0.0)
    inside = fitted.ratios(fresh)[:, fitted.classes.index("a")] <= 1.0
    assert 0.83 < inside.mean() < 0.96


def test_benign_is_skipped_and_classes_are_disjoint():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    assert "benign" not in fitted.classes
    assessed = fitted.assess(blob(np.random.default_rng(1), 5, 0.0), "a")
    for row in assessed:
        assert "b" not in row["inside"]
        assert row["own"]["zone"] in ("inside", "fringe")


def test_the_ratio_grows_as_a_point_walks_away():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    direction = np.ones(D) / np.sqrt(D)
    path = np.asarray([t * direction for t in np.linspace(0, 12, 13)])
    ratios = fitted.ratios(path)[:, fitted.classes.index("a")]
    assert np.all(np.diff(ratios[3:]) > 0)
    assessed = fitted.assess(path, "a")
    assert assessed[-1]["own"]["zone"] == "outside"
    assert assessed[-1]["own"]["p"] == pytest.approx(1 / (400 + 1))


def test_a_tiny_class_still_fits_and_says_it_is_unreliable():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels, k=5)
    assert fitted.regions["tiny"].k == 2
    assert not fitted.regions["tiny"].reliable
    assert fitted.regions["a"].reliable
    assert np.isfinite(fitted.regions["tiny"].tau)


def test_typicality_is_one_at_the_centre_and_small_far_out():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    region = fitted.regions["a"]
    assert region.typicality(0.0) == 1.0
    assert region.typicality(1e9) == pytest.approx(1 / (region.n + 1))


def test_excluding_a_member_scores_it_as_a_newcomer():
    """A member is always near itself; leaving its row out must cost it that."""
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    a = fitted.classes.index("a")
    # The most outlying member of "a": the one whose own row matters most.
    rows = np.flatnonzero(labels == "a")
    row = rows[np.argmax(np.linalg.norm(x[rows], axis=1))]
    kept = fitted.raw(x[row][None], None)[0, a]
    left_out = fitted.raw(x[row][None], int(row))[0, a]
    assert left_out > kept


def test_the_gap_between_two_modes_stays_outside():
    """A class made of two tight clusters is two regions, not one over both."""
    rng = np.random.default_rng(3)
    scale = np.full(D, 0.3)
    x = np.vstack([blob(rng, 150, -5.0, scale), blob(rng, 150, 5.0, scale)])
    labels = np.asarray(["two"] * 300)
    midpoint = np.zeros((1, D))
    fitted = Neighbourhoods.fit(x, labels)
    assert fitted.assess(midpoint, "two")[0]["own"]["zone"] == "outside"


def test_validate_reports_coverage_and_intrusion():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    rng = np.random.default_rng(5)
    test = np.vstack([blob(rng, 100, 0.0), blob(rng, 100, 20.0)])
    test_labels = np.asarray(["a"] * 100 + ["b"] * 100)
    result = validate(fitted, test, test_labels)
    assert result["classes"]["a"]["coverage"] > 0.85
    assert result["classes"]["a"]["intrusion_attack"] == 0.0
    assert result["classes"]["tiny"]["n_test"] == 0
    assert result["classes"]["tiny"]["coverage"] is None
    assert result["overlap"]["b"]["a"] == 0.0


def test_shapes_carry_what_a_view_needs():
    x, labels = corpus()
    shapes = Neighbourhoods.fit(x, labels).shapes()
    assert set(shapes["classes"]) == {"a", "b", "tiny"}
    assert len(shapes["classes"]["a"]["rows"]) == 400
    assert shapes["classes"]["a"]["tau"] > 0


def test_membership_counts_every_region_and_breaks_ties():
    x, labels = corpus()
    fitted = Neighbourhoods.fit(x, labels)
    rng = np.random.default_rng(7)
    # a's own graphs, one graph far from everything, and one benign far off.
    test = np.vstack([blob(rng, 50, 0.0), np.full((1, D), 1000.0), np.full((1, D), -1000.0)])
    test_labels = np.asarray(["a"] * 50 + ["b", "benign"])
    result = membership(fitted, test, test_labels)
    a = result["classes"]["a"]
    assert a["n"] == 50
    assert a["inside_own"] == a["only_own"] + a["own_and_other"]
    assert a["inside_own"] + a["other_only"] + a["none"] == a["n"]
    assert a["inside_own"] > 40
    assert all(a["picked_own"][rule] == a["only_own"] for rule in result["tiebreaks"])
    assert result["classes"]["b"]["none"] == 1
    assert result["classes"]["benign"]["has_region"] is False
    assert result["classes"]["benign"]["picked_own"]["ratio"] == 1  # inside none is right
    # The two far-off graphs are inside none, so predicted benign; nothing lands in b.
    assert result["classes"]["benign"]["predicted_as"]["ratio"] == a["none"] + 2
    assert result["classes"]["b"]["predicted_as"]["ratio"] == 0
    assert len(result["graphs"]) == 51  # benign is left out of the per-graph list
    lost = result["graphs"][-1]
    assert lost["inside"] == [] and lost["pick"] == dict.fromkeys(result["tiebreaks"])


def test_membership_tiebreaks_choose_among_overlapping_regions():
    rng = np.random.default_rng(3)
    # A wide class with a tight one sitting inside it.
    x = np.vstack([rng.normal(size=(300, D)) * 3.0, rng.normal(size=(300, D)) * 0.3])
    labels = np.asarray(["wide"] * 300 + ["tight"] * 300)
    fitted = Neighbourhoods.fit(x, labels)
    test = np.vstack([rng.normal(size=(40, D)) * 0.3])
    result = membership(fitted, test, np.asarray(["tight"] * 40))
    tight = result["classes"]["tight"]
    assert tight["own_and_other"] > 30
    # Local evidence finds the tight class; every rule picks among regions it is in.
    assert tight["picked_own"]["nearest"] > 35
    for graph in result["graphs"]:
        for pick in graph["pick"].values():
            assert pick is None or pick in graph["inside"]
