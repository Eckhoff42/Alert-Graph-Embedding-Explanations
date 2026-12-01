"""Pair sampling: the file where the training objective is actually specified."""

from __future__ import annotations

import numpy as np
import pytest

from alertgraph.gen.config import PairConfig
from alertgraph.gen.pairs import NEGATIVE, POSITIVE, PairSampler, fixed_pairs

from tests.gen_helpers import make_set

COUNTS = {"benign": 60, "cracking": 12, "dnsteal": 9, "wpscan": 4}


def sampler(counts=None, *, config=None, seed=0) -> tuple[PairSampler, np.ndarray]:
    _, labels = make_set(counts or COUNTS)
    return PairSampler(np.arange(len(labels)), labels,
                       config or PairConfig(), seed=seed), labels


class TestInvariants:
    def test_benign_is_never_paired_with_benign(self):
        """The defining property of this objective.

        Benign traffic is not one phenomenon, so the model is never told that
        two benign graphs should resemble each other -- in either direction.
        """
        s, labels = sampler()
        batch = s.sample(600)
        left, right = labels[batch.left], labels[batch.right]
        assert not ((left == "benign") & (right == "benign")).any()

    def test_positives_are_same_class_and_never_benign(self):
        s, labels = sampler()
        batch = s.sample(600)
        positive = batch.labels == POSITIVE
        assert (labels[batch.left][positive] == labels[batch.right][positive]).all()
        assert (labels[batch.left][positive] != "benign").all()

    def test_positives_never_pair_a_graph_with_itself(self):
        s, _ = sampler()
        batch = s.sample(600)
        assert (batch.left != batch.right).all()

    def test_negatives_are_always_cross_label(self):
        s, labels = sampler()
        batch = s.sample(600)
        negative = batch.labels == NEGATIVE
        assert (labels[batch.left][negative] != labels[batch.right][negative]).all()

    def test_labels_are_only_plus_or_minus_one(self):
        s, _ = sampler()
        assert set(s.sample(200).labels.tolist()) == {POSITIVE, NEGATIVE}

    def test_batches_are_balanced(self):
        s, _ = sampler()
        batch = s.sample(200)
        assert (batch.labels == POSITIVE).sum() == 100


class TestNegativeMix:
    def test_honours_the_benign_share(self):
        s, _ = sampler(config=PairConfig(p_benign_negative=0.7), seed=11)
        kinds = np.concatenate([s.sample(400).kinds for _ in range(10)])
        negatives = kinds[kinds != "same_attack"]
        share = (negatives == "benign_attack").mean()
        assert 0.65 < share < 0.75

    def test_all_negatives_are_benign_when_asked(self):
        s, _ = sampler(config=PairConfig(p_benign_negative=1.0))
        kinds = s.sample(400).kinds
        assert not (kinds == "attack_attack").any()

    def test_falls_back_when_one_rule_is_impossible(self):
        # No benign graphs at all: every negative has to be attack-vs-attack.
        s, _ = sampler({"cracking": 10, "dnsteal": 8}, config=PairConfig(p_benign_negative=0.9))
        kinds = s.sample(200).kinds
        assert set(kinds[kinds != "same_attack"].tolist()) == {"attack_attack"}


class TestEligibility:
    def test_a_singleton_class_supplies_no_positives(self):
        s, labels = sampler({"benign": 30, "cracking": 8, "webshell": 1})
        assert "webshell" not in s.positive_classes
        assert "webshell" in s.attack_classes
        positive = s.sample(400)
        rows = positive.labels == POSITIVE
        assert "webshell" not in set(labels[positive.left][rows].tolist())

    def test_refuses_clearly_when_no_positive_pair_exists(self):
        s, _ = sampler({"benign": 30, "cracking": 1})
        with pytest.raises(ValueError, match="no attack class"):
            s.sample(10)

    def test_small_classes_are_not_drowned_by_large_ones(self):
        s, labels = sampler({"benign": 50, "cracking": 200, "wpscan": 4},
                            config=PairConfig(uniform_over_classes=True), seed=5)
        batch = s.sample(800)
        drawn = labels[batch.left][batch.labels == POSITIVE]
        # Uniform over the two eligible classes, not proportional to 200 vs 4.
        assert 0.35 < (drawn == "wpscan").mean() < 0.65


class TestLayout:
    def test_flat_interleaves_for_reshape_and_split(self):
        s, _ = sampler()
        batch = s.sample(64)
        flat = batch.flat
        np.testing.assert_array_equal(flat[0::2], batch.left)
        np.testing.assert_array_equal(flat[1::2], batch.right)

    def test_fixed_pairs_are_reproducible(self):
        _, labels = make_set(COUNTS)
        idx = np.arange(len(labels))
        a = fixed_pairs(idx, labels, PairConfig(), 100, seed=7)
        b = fixed_pairs(idx, labels, PairConfig(), 100, seed=7)
        c = fixed_pairs(idx, labels, PairConfig(), 100, seed=8)
        np.testing.assert_array_equal(a.left, b.left)
        assert not np.array_equal(a.left, c.left)

    def test_stays_inside_the_split_it_was_given(self):
        _, labels = make_set(COUNTS)
        allowed = np.arange(0, len(labels), 2)
        batch = PairSampler(allowed, labels, PairConfig(), seed=1).sample(200)
        assert set(batch.left.tolist()) <= set(allowed.tolist())
        assert set(batch.right.tolist()) <= set(allowed.tolist())
