"""Configuration for graph embedding network training.

Frozen dataclasses with a `validate()`, matching `alertgraph.config`. Several
defaults are pinned by defects and coupling in the vendored reference
implementation rather than by taste; each of those carries a comment naming the
line it is working around.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field

# Every attack label seen across the AIT scenarios. Only used to order report
# tables deterministically; unknown labels are appended as they turn up.
BENIGN = "benign"


@dataclass(frozen=True, slots=True)
class DataConfig:
    """How the graph set is cut down and carved up."""

    # The full benign population is ~98% of every scenario and dominates
    # wall-clock without adding much: subsample it before splitting.
    max_benign: int = 4000
    max_attack: int | None = None
    train_frac: float = 0.6
    val_frac: float = 0.2
    # Classes with fewer than this many graphs cannot be stratified across
    # three splits; they go to test whole and are reported as unseen.
    min_class_size: int = 3
    # Graphs above this many nodes are dropped (the builder already caps at
    # 200, so this is only a further dev-time speed knob).
    max_nodes: int | None = None
    standardise: bool = True
    # Attack classes dropped whole before encoding, as if the builder had
    # never produced them: they are in no split, no gallery and no table.
    exclude_classes: tuple[str, ...] = ()

    @property
    def test_frac(self) -> float:
        return 1.0 - self.train_frac - self.val_frac

    def validate(self) -> None:
        if not 0.0 < self.train_frac < 1.0:
            raise ValueError("train_frac must be in (0, 1)")
        if not 0.0 < self.val_frac < 1.0:
            raise ValueError("val_frac must be in (0, 1)")
        if self.test_frac <= 0.0:
            raise ValueError("train_frac + val_frac must be < 1")
        if self.max_benign < 0:
            raise ValueError("max_benign must be >= 0")
        if self.min_class_size < 2:
            raise ValueError("min_class_size must be >= 2")
        if BENIGN in self.exclude_classes:
            raise ValueError("benign cannot be excluded; cap it with max_benign instead")


@dataclass(frozen=True, slots=True)
class PairConfig:
    """Which pairs are similar, which are dissimilar, and how often.

    The asymmetry here is the whole point of the objective: two graphs of the
    same attack class are a positive, benign-vs-attack is a negative, and two
    benign graphs are *neither*. Benign traffic is not one phenomenon, so
    pulling all of it together would be a false claim -- and with benign at 98%
    of the corpus it would also swamp everything else.
    """

    # Share of negatives drawn as (benign, attack). The rest are
    # (attack A, attack B) with A != B, which is what stops the attack classes
    # collapsing onto each other once they have all been pushed off benign.
    p_benign_negative: float = 0.7
    # Positive classes are drawn uniformly, not in proportion to their size, so
    # wpscan (11 graphs) is not drowned out by cracking (353).
    uniform_over_classes: bool = True
    # On a pooled dataset, the share of pairs whose two graphs come from
    # different scenario files.
    #
    # Left at None the two sides are drawn independently, which on eight files
    # of wildly different sizes means almost every pair is cross-file and the
    # large scenarios supply both halves of most of them. Setting it steers the
    # mix directly: a same-file pair asks whether two graphs from one host
    # estate look alike, a cross-file pair asks whether the same attack looks
    # alike on infrastructure with nothing in common -- and that second
    # question is the one a model has to answer to be worth anything. Both are
    # wanted, so the default for a multi-scenario run is half and half.
    #
    # Ignored when the dataset has no scenario labels, and fallen back on
    # whenever a class lives in only one file (or in no file twice).
    p_cross_scenario: float | None = None

    def validate(self) -> None:
        if not 0.0 <= self.p_benign_negative <= 1.0:
            raise ValueError("p_benign_negative must be in [0, 1]")
        if self.p_cross_scenario is not None and not 0.0 <= self.p_cross_scenario <= 1.0:
            raise ValueError("p_cross_scenario must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Graph embedding network shape.

    Constraints imposed by `Graph-Matching-Networks/GMN/graphembeddingnetwork.py`:

    * `prop_type` must be `"embedding"`; the shipped `configure.py` leaves it at
      `"matching"`, which sizes the GRU for an extra cross-graph attention
      input that a GEN never produces (lines 199-202).
    * with `node_update_type="gru"` the GRU is built with input width
      `node_state_dim * 2`, while the only thing fed to it is the aggregated
      message of width `edge_hidden_sizes[-1]` -- so those two must be equal.
    * `layer_norm=True` raises: `nn.LayerNorm()` is constructed with no
      arguments (lines 175-176) and line 298 reads `nn.self.layer_norm2`.
    * `aggregation_type="max"` calls `torch.FloatTensor` on a bool tensor
      (line 419) and raises.
    """

    node_state_dim: int = 64
    edge_state_dim: int = 16
    graph_rep_dim: int = 128
    n_prop_layers: int = 3
    share_prop_params: bool = True
    node_update_type: str = "gru"
    # The alert graphs are directed DAGs in time order, so backward messages
    # carry genuinely different information and get their own parameters.
    use_reverse_direction: bool = True
    reverse_dir_param_different: bool = True
    edge_net_init_scale: float = 0.1
    gated: bool = True
    # `mean`, not `sum`: these graphs span 2 to 200 nodes, and summed node
    # states make a graph's embedding norm a proxy for its size. Implemented by
    # `gen.model.ScaledGraphAggregator`, since upstream only does sum.
    aggregation_type: str = "mean"

    @property
    def edge_hidden_sizes(self) -> list[int]:
        return [self.node_state_dim * 2, self.node_state_dim * 2]

    @property
    def node_hidden_sizes(self) -> list[int]:
        return [self.node_state_dim * 2]

    def validate(self) -> None:
        if self.node_update_type not in ("gru", "mlp", "residual"):
            raise ValueError(f"unknown node_update_type: {self.node_update_type}")
        if self.node_update_type == "gru" and self.edge_hidden_sizes[-1] != self.node_state_dim * 2:
            raise ValueError(
                "with the GRU node update, edge_hidden_sizes[-1] must equal "
                "node_state_dim * 2"
            )
        if self.n_prop_layers < 1:
            raise ValueError("n_prop_layers must be >= 1")
        if self.aggregation_type not in ("sum", "mean", "sqrt_n"):
            raise ValueError(f"unsupported aggregation_type: {self.aggregation_type}")

    def build_config(self, node_feature_dim: int, edge_feature_dim: int) -> dict:
        """The nested dict the GMN constructors take.

        A fresh dict every call, deliberately: `GraphAggregator.build_model`
        rewrites `node_hidden_sizes[-1]` in place (line 375), so a shared dict
        would silently give the second model a different architecture.
        """
        return {
            "encoder": {
                "node_feature_dim": node_feature_dim,
                "edge_feature_dim": edge_feature_dim,
                "node_hidden_sizes": [self.node_state_dim],
                "edge_hidden_sizes": [self.edge_state_dim],
            },
            "aggregator": {
                "node_hidden_sizes": [self.graph_rep_dim],
                # Must not be None: GraphAggregator.build_model leaves MLP2
                # unbound otherwise and returns it (line 393).
                "graph_transform_sizes": [self.graph_rep_dim],
                "input_size": [self.node_state_dim],
                "gated": self.gated,
                "aggregation_type": self.aggregation_type,
            },
            "graph_embedding_net": {
                "node_state_dim": self.node_state_dim,
                "edge_state_dim": self.edge_state_dim,
                "edge_hidden_sizes": self.edge_hidden_sizes,
                "node_hidden_sizes": self.node_hidden_sizes,
                "n_prop_layers": self.n_prop_layers,
                "share_prop_params": self.share_prop_params,
                "edge_net_init_scale": self.edge_net_init_scale,
                "node_update_type": self.node_update_type,
                "use_reverse_direction": self.use_reverse_direction,
                "reverse_dir_param_different": self.reverse_dir_param_different,
                "layer_norm": False,
                "prop_type": "embedding",
            },
        }


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Optimisation settings."""

    n_steps: int = 2000
    batch_size: int = 32          # pairs, so 64 graphs per forward pass
    learning_rate: float = 1e-3   # the paper's 1e-4 assumes 500k steps
    weight_decay: float = 1e-5
    margin: float = 1.0
    clip_value: float = 10.0
    graph_vec_regularizer_weight: float = 1e-6
    eval_every: int = 100
    n_val_pairs: int = 2000
    n_test_pairs: int = 4000
    n_threads: int = 8
    # Keep the weights every this many steps (0: only the best), so a run can
    # be scored at several points of training rather than only at its peak.
    save_every: int = 0

    def validate(self) -> None:
        if self.n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.eval_every < 1:
            raise ValueError("eval_every must be >= 1")
        if self.save_every < 0:
            raise ValueError("save_every must be >= 0")


@dataclass(frozen=True, slots=True)
class GenConfig:
    """Everything one training run needs."""

    data: DataConfig = field(default_factory=DataConfig)
    pairs: PairConfig = field(default_factory=PairConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 0

    def validate(self) -> None:
        self.data.validate()
        self.pairs.validate()
        self.model.validate()
        self.training.validate()

    def to_dict(self) -> dict:
        return {
            "data": asdict(self.data),
            "pairs": asdict(self.pairs),
            "model": asdict(self.model),
            "training": asdict(self.training),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "GenConfig":
        """Rebuild a config from `report.json`, for re-evaluating a finished run.

        Unknown keys are dropped rather than raising: a run written by an older
        version should still be re-evaluable, and a field that no longer exists
        is exactly the case where falling back to the current default is right.
        """
        def build(kind, values):
            fields = {f.name for f in dataclasses.fields(kind)}
            # JSON has no tuples; a list field would make the frozen config unhashable.
            return kind(**{k: tuple(v) if isinstance(v, list) else v
                           for k, v in (values or {}).items() if k in fields})

        return cls(
            data=build(DataConfig, payload.get("data")),
            pairs=build(PairConfig, payload.get("pairs")),
            model=build(ModelConfig, payload.get("model")),
            training=build(TrainConfig, payload.get("training")),
            seed=int(payload.get("seed", 0)),
        )
