"""Pooling several build runs: cross-scenario splits and same/cross-file pairs.

These cover the part of the pipeline that the single-scenario tests cannot
reach -- what happens once graphs carry the file they came from.
"""

from __future__ import annotations

import numpy as np
import pytest

from alertgraph.gen.config import DataConfig, PairConfig
from alertgraph.gen.data import split_by_scenario
from alertgraph.gen.pairs import PairSampler

from tests.gen_helpers import make_set

SCENARIOS = ("alpha", "bravo", "charlie", "delta")


def pooled(counts_per_scenario: dict[str, dict[str, int]], seed: int = 0):
    """Graphs, labels and scenarios for a set built from several files."""
    labels: list[str] = []
    scenarios: list[str] = []
    graphs = []
    for i, (scenario, counts) in enumerate(sorted(counts_per_scenario.items())):
        part, part_labels = make_set(counts, seed=seed + i + 1)
        graphs.extend(part)
        labels.extend(part_labels.tolist())
        scenarios.extend([scenario] * len(part))
    return graphs, np.asarray(labels), np.asarray(scenarios)


COUNTS = {s: {"benign": 20, "cracking": 6, "dnsteal": 4} for s in SCENARIOS}


class TestSplitByScenario:
    def test_test_split_is_exactly_the_held_out_files(self):
        _, labels, scenarios = pooled(COUNTS)
        splits = split_by_scenario(scenarios, labels, ["charlie"], DataConfig(), seed=0)

        assert set(scenarios[splits.test].tolist()) == {"charlie"}
        assert "charlie" not in scenarios[splits.train].tolist()
        assert "charlie" not in scenarios[splits.val].tolist()

    def test_every_graph_lands_in_exactly_one_split(self):
        _, labels, scenarios = pooled(COUNTS)
        splits = split_by_scenario(scenarios, labels, ["alpha", "delta"], DataConfig(), seed=0)

        everything = np.concatenate([splits.train, splits.val, splits.test])
        assert sorted(everything.tolist()) == list(range(len(labels)))

    def test_train_and_val_both_get_every_class(self):
        _, labels, scenarios = pooled(COUNTS)
        splits = split_by_scenario(scenarios, labels, ["delta"], DataConfig(), seed=0)

        assert set(labels[splits.train].tolist()) == {"benign", "cracking", "dnsteal"}
        assert set(labels[splits.val].tolist()) == {"benign", "cracking", "dnsteal"}

    def test_records_what_was_held_out(self):
        _, labels, scenarios = pooled(COUNTS)
        splits = split_by_scenario(scenarios, labels, ["alpha"], DataConfig(), seed=0)

        assert splits.holdout_scenarios == ("alpha",)
        assert splits.by_scenario

    def test_a_class_only_in_the_held_out_file_is_reported_unseen(self):
        counts = dict(COUNTS)
        counts["delta"] = {"benign": 20, "cracking": 6, "wpscan": 5}
        _, labels, scenarios = pooled(counts)
        splits = split_by_scenario(scenarios, labels, ["delta"], DataConfig(), seed=0)

        assert "wpscan" in splits.unseen_classes
        # Five graphs is not an anecdote, so it still counts towards the macro
        # averages; that is the whole point of holding a scenario back.
        assert "wpscan" not in splits.macro_exclude

    def test_a_one_graph_unseen_class_is_kept_out_of_the_macro_average(self):
        counts = dict(COUNTS)
        counts["delta"] = {"benign": 20, "cracking": 6, "webshell": 1}
        _, labels, scenarios = pooled(counts)
        splits = split_by_scenario(scenarios, labels, ["delta"], DataConfig(), seed=0)

        assert "webshell" in splits.unseen_classes
        assert "webshell" in splits.macro_exclude

    def test_unknown_scenario_is_refused(self):
        _, labels, scenarios = pooled(COUNTS)
        with pytest.raises(ValueError, match="not present"):
            split_by_scenario(scenarios, labels, ["nowhere"], DataConfig(), seed=0)

    def test_holding_nothing_out_is_refused(self):
        _, labels, scenarios = pooled(COUNTS)
        with pytest.raises(ValueError, match="at least one scenario"):
            split_by_scenario(scenarios, labels, [], DataConfig(), seed=0)

    def test_holding_everything_out_is_refused(self):
        _, labels, scenarios = pooled(COUNTS)
        with pytest.raises(ValueError, match="nothing to train on"):
            split_by_scenario(scenarios, labels, list(SCENARIOS), DataConfig(), seed=0)

    def test_is_deterministic_for_a_seed(self):
        _, labels, scenarios = pooled(COUNTS)
        a = split_by_scenario(scenarios, labels, ["bravo"], DataConfig(), seed=7)
        b = split_by_scenario(scenarios, labels, ["bravo"], DataConfig(), seed=7)
        assert np.array_equal(a.train, b.train)
        assert np.array_equal(a.val, b.val)


class TestPairOrigins:
    def sampler(self, p_cross: float | None, counts=None, seed: int = 0) -> PairSampler:
        _, labels, scenarios = pooled(counts or COUNTS)
        return PairSampler(
            np.arange(len(labels)), labels,
            PairConfig(p_cross_scenario=p_cross), seed=seed, scenarios=scenarios,
        )

    def test_origin_is_read_off_the_drawn_graphs(self):
        _, labels, scenarios = pooled(COUNTS)
        sampler = PairSampler(np.arange(len(labels)), labels,
                              PairConfig(p_cross_scenario=0.5), seed=0,
                              scenarios=scenarios)
        batch = sampler.sample(400)
        expected = np.where(scenarios[batch.left] == scenarios[batch.right],
                            "same_file", "cross_file")
        assert np.array_equal(batch.origins, expected)

    def test_both_kinds_are_drawn(self):
        batch = self.sampler(0.5).sample(600)
        counts = dict(zip(*np.unique(batch.origins, return_counts=True)))
        assert counts.get("same_file", 0) > 50
        assert counts.get("cross_file", 0) > 50

    def test_the_share_follows_the_knob(self):
        mostly_cross = self.sampler(0.9).sample(800)
        mostly_same = self.sampler(0.1).sample(800)
        share = lambda b: float((b.origins == "cross_file").mean())  # noqa: E731
        assert share(mostly_cross) > 0.75
        assert share(mostly_same) < share(mostly_cross)

    def test_positives_honour_the_knob_too(self):
        batch = self.sampler(0.9).sample(800)
        positives = batch.labels > 0
        assert float((batch.origins[positives] == "cross_file").mean()) > 0.7

    def test_a_class_in_one_file_only_falls_back_rather_than_failing(self):
        counts = {s: {"benign": 20, "cracking": 6} for s in SCENARIOS}
        # Only alpha has dnsteal, so a cross-file dnsteal positive cannot exist.
        counts["alpha"] = {"benign": 20, "cracking": 6, "dnsteal": 5}
        batch = self.sampler(1.0, counts=counts).sample(600)

        _, labels, scenarios = pooled(counts)
        dnsteal = (labels[batch.left] == "dnsteal") & (labels[batch.right] == "dnsteal")
        assert dnsteal.any()
        # Every dnsteal positive had to come from the one file that holds them.
        assert (batch.origins[dnsteal] == "same_file").all()

    def test_without_the_knob_pairs_are_drawn_freely(self):
        sampler = self.sampler(None)
        assert not sampler.steers_scenarios
        batch = sampler.sample(200)
        # Origins are still recorded -- they describe the draw, not the intent.
        assert set(batch.origins.tolist()) <= {"same_file", "cross_file"}

    def test_a_dataset_without_scenarios_records_no_origin(self):
        graphs, labels = make_set({"benign": 20, "cracking": 6, "dnsteal": 4}, seed=3)
        sampler = PairSampler(np.arange(len(labels)), labels,
                              PairConfig(p_cross_scenario=0.5), seed=0,
                              scenarios=np.full(len(labels), ""))
        assert not sampler.steers_scenarios
        assert set(sampler.sample(100).origins.tolist()) == {""}

    def test_describe_reports_which_classes_can_cross(self):
        counts = {s: {"benign": 20, "cracking": 6} for s in SCENARIOS}
        counts["alpha"] = {"benign": 20, "cracking": 6, "dnsteal": 5}
        sampler = self.sampler(0.5, counts=counts)
        described = sampler.describe()

        assert described["classes_in_multiple_files"] == ["cracking"]
        assert described["p_cross_scenario"] == 0.5
