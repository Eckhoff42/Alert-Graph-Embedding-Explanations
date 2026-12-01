"""The model, the training loop and the metrics, on small synthetic graph sets."""

from __future__ import annotations

import numpy as np
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")

from alertgraph.gen.config import (  # noqa: E402
    DataConfig,
    GenConfig,
    ModelConfig,
    PairConfig,
    TrainConfig,
)
from alertgraph.gen.data import Dataset, collate, split_graphs  # noqa: E402
from alertgraph.gen.evaluate import (  # noqa: E402
    detection_metrics,
    pair_metrics,
    pairwise_distances,
    retrieval_metrics,
)
from alertgraph.gen.model import build_model, embed_all, forward_graphs  # noqa: E402
from alertgraph.gen.pairs import PairSampler, fixed_pairs  # noqa: E402
from alertgraph.gen.train import evaluate_pairs, train  # noqa: E402

from tests.gen_helpers import EDGE_DIM, NODE_DIM, make_graph, make_set  # noqa: E402

COUNTS = {"benign": 40, "cracking": 12, "dnsteal": 10, "wpscan": 6}


def dataset() -> tuple[Dataset, object]:
    graphs, labels = make_set(COUNTS, seed=1)
    data = Dataset(graphs, labels, np.full(len(labels), "", dtype="<U1"),
                   NODE_DIM, EDGE_DIM, [Path("synthetic")], "test", "minimal")
    return data, split_graphs(labels, DataConfig(), seed=0)


class TestModelShape:
    def test_one_vector_per_graph(self):
        model = build_model(ModelConfig(graph_rep_dim=32), NODE_DIM, EDGE_DIM)
        graphs = [make_graph("a", n, seed=n) for n in (2, 7, 3)]
        assert tuple(forward_graphs(model, graphs).shape) == (3, 32)

    def test_two_models_from_one_config_match(self):
        # GraphAggregator.build_model rewrites node_hidden_sizes[-1] in place,
        # so a shared config would silently give the second model a different
        # architecture. build_model deep-copies to stop that.
        config = ModelConfig(graph_rep_dim=32)
        a = build_model(config, NODE_DIM, EDGE_DIM)
        b = build_model(config, NODE_DIM, EDGE_DIM)
        assert [p.shape for p in a.parameters()] == [p.shape for p in b.parameters()]

    def test_batching_does_not_change_an_embedding(self):
        model = build_model(ModelConfig(graph_rep_dim=16), NODE_DIM, EDGE_DIM)
        model.eval()
        graphs = [make_graph("a", n, seed=n) for n in (2, 5, 3, 8)]
        with torch.no_grad():
            together = forward_graphs(model, graphs).numpy()
            alone = np.concatenate([forward_graphs(model, [g]).numpy() for g in graphs])
        np.testing.assert_allclose(together, alone, atol=1e-5)

    @pytest.mark.parametrize("aggregation", ["sum", "mean", "sqrt_n"])
    def test_every_aggregation_runs(self, aggregation):
        model = build_model(ModelConfig(graph_rep_dim=16, aggregation_type=aggregation),
                            NODE_DIM, EDGE_DIM)
        out = forward_graphs(model, [make_graph("a", 3), make_graph("b", 6)])
        assert torch.isfinite(out).all()

    def test_mean_aggregation_is_size_invariant(self):
        """Two copies of the same node pattern must not drift apart by length.

        Under plain summation a graph's embedding norm grows with its node
        count, so distance starts reporting size rather than content -- these
        graphs run from 2 to 200 nodes.
        """
        def repeated(n):
            g = make_graph("a", 2, seed=0)
            return type(g)(
                x=np.tile(g.x[:1], (n, 1)),
                edge_attr=np.zeros((0, EDGE_DIM), np.float32),
                src=np.zeros(0, np.int64), dst=np.zeros(0, np.int64), y="a",
            )

        for aggregation, expect_close in (("mean", True), ("sum", False)):
            model = build_model(ModelConfig(graph_rep_dim=16, aggregation_type=aggregation),
                                NODE_DIM, EDGE_DIM)
            model.eval()
            with torch.no_grad():
                out = forward_graphs(model, [repeated(2), repeated(40)]).numpy()
            close = np.allclose(out[0], out[1], atol=1e-4)
            assert close is expect_close, aggregation


class TestTraining:
    def test_learns_to_separate_the_classes(self):
        data, splits = dataset()
        config = GenConfig(
            model=ModelConfig(graph_rep_dim=32, n_prop_layers=2),
            training=TrainConfig(n_steps=120, batch_size=16, eval_every=40,
                                 n_val_pairs=200, n_threads=2),
        )
        result = train(data, splits, config)

        assert result.history.loss[-1] < result.history.loss[0]
        # Same-class pairs end up closer than cross-label ones.
        assert result.history.sim_pos[-1] > result.history.sim_neg[-1]
        assert result.best_val_auc > 0.7

    def test_returns_the_best_checkpoint_not_the_last(self):
        data, splits = dataset()
        config = GenConfig(training=TrainConfig(n_steps=60, batch_size=8, eval_every=20,
                                               n_val_pairs=100, n_threads=2))
        result = train(data, splits, config)
        scores = evaluate_pairs(result.model, data.graphs, result.val_pairs)
        from alertgraph.gen.train import roc_auc
        assert roc_auc(scores, result.val_pairs.labels) == pytest.approx(
            result.best_val_auc, abs=1e-6)

    def test_is_reproducible_for_a_seed(self):
        data, splits = dataset()
        config = GenConfig(training=TrainConfig(n_steps=30, batch_size=8, eval_every=30,
                                                n_val_pairs=60, n_threads=2))
        first = train(data, splits, config).history.loss
        second = train(data, splits, config).history.loss
        assert first == second


class TestMetrics:
    def test_distances_are_symmetric_and_zero_on_the_diagonal(self):
        x = np.random.default_rng(0).normal(size=(8, 5))
        d = pairwise_distances(x)
        np.testing.assert_allclose(d, d.T, atol=1e-9)
        np.testing.assert_allclose(np.diag(d), 0, atol=1e-9)

    def test_perfect_retrieval_on_perfectly_clustered_classes(self):
        labels = np.array(["benign"] * 6 + ["dirb"] * 4 + ["dnsteal"] * 4)
        centres = {"benign": 0.0, "dirb": 10.0, "dnsteal": 20.0}
        emb = np.stack([np.full(3, centres[l]) for l in labels])
        emb += np.random.default_rng(0).normal(0, 0.01, emb.shape)
        out = retrieval_metrics(emb, labels)
        assert out["macro_p_at_1"] == 1.0
        assert out["macro_map"] == 1.0

    def test_macro_average_ignores_excluded_classes(self):
        labels = np.array(["dirb"] * 4 + ["wpscan"] * 3)
        emb = np.random.default_rng(1).normal(size=(7, 4))
        out = retrieval_metrics(emb, labels, macro_exclude=frozenset({"wpscan"}))
        assert out["classes_scored"] == ["dirb"]

    def test_a_class_with_nothing_to_retrieve_is_reported_not_scored(self):
        labels = np.array(["benign"] * 5 + ["dirb"] * 3 + ["webshell"])
        emb = np.random.default_rng(2).normal(size=(9, 4))
        out = retrieval_metrics(emb, labels)
        assert out["per_class"]["webshell"]["n_relevant"] == 0
        assert "webshell" not in out["classes_scored"]

    def test_pair_auc_splits_by_negative_kind(self):
        _, labels = make_set(COUNTS)
        batch = fixed_pairs(np.arange(len(labels)), labels, PairConfig(), 300, seed=0)
        scores = np.where(batch.labels > 0, -0.1, -9.0)
        out = pair_metrics(scores, batch)
        assert out["auc_all"] == 1.0
        assert out["auc_vs_benign_attack"] == 1.0
        assert out["auc_vs_attack_attack"] == 1.0
        assert out["mean_dist_positive"] < out["mean_dist_negative"]

    def test_detection_reports_lift_over_the_base_rate(self):
        labels = np.array(["benign"] * 20 + ["dirb"] * 5)
        emb = np.zeros((25, 2))
        emb[labels == "dirb"] = 10.0
        out = detection_metrics(emb, labels, emb, labels)
        assert out["available"]
        assert out["average_precision"] == pytest.approx(1.0)
        assert out["lift_over_base_rate"] > 1.0


class TestEmbedAll:
    def test_covers_every_graph_however_it_is_batched(self):
        data, splits = dataset()
        model = build_model(ModelConfig(graph_rep_dim=16), NODE_DIM, EDGE_DIM)
        big = embed_all(model, data.graphs, splits.test, node_budget=10_000)
        small = embed_all(model, data.graphs, splits.test, node_budget=4)
        assert big.shape == (len(splits.test), 16)
        np.testing.assert_allclose(big, small, atol=1e-5)


class TestPairEvaluation:
    def test_chunking_does_not_change_the_scores(self):
        from alertgraph.gen.pairs import fixed_pairs as _fixed

        graphs, labels = make_set(COUNTS, seed=2)
        batch = _fixed(np.arange(len(labels)), labels, PairConfig(), 80, seed=0)
        model = build_model(ModelConfig(graph_rep_dim=16), NODE_DIM, EDGE_DIM)
        whole = evaluate_pairs(model, graphs, batch, node_budget=1_000_000)
        # A budget smaller than a single pair still has to make progress.
        tiny = evaluate_pairs(model, graphs, batch, node_budget=1)
        assert whole.shape == (80,)
        np.testing.assert_allclose(whole, tiny, atol=1e-5)
