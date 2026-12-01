"""Graph embedding network training on built alert graphs.

The objective: graphs of the same attack class embed close together, while
benign-vs-attack and attack-vs-other-attack pairs are pushed apart. Benign
graphs are never asked to resemble each other.

Importing this package pulls in torch and the vendored Graph Matching Networks
reference implementation, so the core graph builder does not import it.

    from alertgraph.gen import GenConfig, run
    result = run("reports/<run>", GenConfig())
"""

from .config import DataConfig, GenConfig, ModelConfig, PairConfig, TrainConfig
from .data import (
    Dataset, FeatureStats, Splits, load_dataset, scenario_name,
    split_by_scenario, split_graphs, standardise,
)
from .evaluate import evaluate_space
from .explain import (
    ExplainSession, PERTURBATIONS, apply_deletions, enumerate_edits, leaf_nodes,
    serve as explain_serve,
)
from .model import build_model, embed_all, mean_pool_baseline
from .pairs import PairSampler, fixed_pairs
from .runner import RunResult, run, run_name
from .train import train

__all__ = [
    "DataConfig", "Dataset", "ExplainSession", "FeatureStats", "GenConfig",
    "ModelConfig", "PERTURBATIONS", "PairConfig", "PairSampler", "RunResult",
    "Splits", "TrainConfig", "apply_deletions", "build_model", "embed_all",
    "enumerate_edits", "evaluate_space", "explain_serve", "fixed_pairs",
    "leaf_nodes", "load_dataset",
    "mean_pool_baseline", "run", "run_name", "scenario_name", "split_by_scenario",
    "split_graphs", "standardise", "train",
]
