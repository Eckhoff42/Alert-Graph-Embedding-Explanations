"""The training loop: pairwise margin loss over sampled graph pairs."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ._gmn import euclidean_distance, pairwise_loss, reshape_and_split_tensor
from .config import GenConfig
from .data import Dataset, Splits
from .model import build_model, default_device, forward_graphs
from .pairs import POSITIVE, PairBatch, PairSampler, fixed_pairs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)


def pair_scores(model, graphs, batch: PairBatch) -> torch.Tensor:
    """Similarity per pair: negative squared Euclidean, matching the margin loss.

    The pair's two sides are embedded together in one interleaved batch so that
    `reshape_and_split_tensor` can pull them apart aligned.
    """
    vectors = forward_graphs(model, [graphs[i] for i in batch.flat])
    x, y = reshape_and_split_tensor(vectors, 2)
    return -euclidean_distance(x, y)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC for `+1`/`-1` labels; `nan` when only one class is present."""
    from sklearn.metrics import roc_auc_score

    binary = (labels > 0).astype(int)
    if binary.min() == binary.max():
        return float("nan")
    return float(roc_auc_score(binary, scores))


@dataclass(slots=True)
class TrainHistory:
    steps: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    sim_pos: list[float] = field(default_factory=list)
    sim_neg: list[float] = field(default_factory=list)
    eval_steps: list[int] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "steps": self.steps, "loss": self.loss,
            "sim_pos": self.sim_pos, "sim_neg": self.sim_neg,
            "eval_steps": self.eval_steps, "val_auc": self.val_auc,
        }


@dataclass(slots=True)
class TrainResult:
    model: object
    history: TrainHistory
    best_val_auc: float
    best_step: int
    val_pairs: PairBatch
    elapsed_s: float
    # What the sampler actually drew, per pool and per same/cross file, so the
    # report states the realised mix rather than the requested one.
    sampler: dict = field(default_factory=dict)
    pair_origins: dict = field(default_factory=dict)
    # One entry per `save_every` checkpoint: its step, file and the validation
    # AUC at that step (None when the step was not an eval step).
    checkpoints: list[dict] = field(default_factory=list)


@torch.no_grad()
def evaluate_pairs(model, graphs, batch: PairBatch, node_budget: int = 20000) -> np.ndarray:
    """Scores for a fixed pair set, chunked on node count.

    Chunking on pairs rather than nodes would swing memory by two orders of
    magnitude, since a pair can be two 2-node graphs or two 200-node ones.
    """
    model.eval()
    out, start = [], 0
    while start < len(batch):
        stop, nodes = start, 0
        while stop < len(batch):
            cost = graphs[batch.left[stop]].n_nodes + graphs[batch.right[stop]].n_nodes
            if stop > start and nodes + cost > node_budget:
                break
            nodes += cost
            stop += 1
        out.append(pair_scores(model, graphs, PairBatch(
            batch.left[start:stop], batch.right[start:stop],
            batch.labels[start:stop], batch.kinds[start:stop],
            batch.origins[start:stop],
        )).cpu().numpy())
        start = stop
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train(
    dataset: Dataset,
    splits: Splits,
    config: GenConfig,
    *,
    checkpoint_dir: str | Path | None = None,
    progress=None,
) -> TrainResult:
    """Train a GEN so same-attack pairs pull together and cross-label pairs push apart."""
    torch.set_num_threads(max(1, min(config.training.n_threads, torch.get_num_threads() or 1)))
    seed_everything(config.seed)

    sampler = PairSampler(splits.train, dataset.labels, config.pairs,
                          seed=config.seed + 3, scenarios=dataset.scenarios)
    val_pairs = fixed_pairs(splits.val, dataset.labels, config.pairs,
                            config.training.n_val_pairs, seed=config.seed + 4,
                            scenarios=dataset.scenarios)

    device = default_device()
    if progress:
        progress.note(f"  device {device}")
    model = build_model(config.model, dataset.node_dim, dataset.edge_dim).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    history = TrainHistory()
    origin_counts: dict[str, int] = {}
    best_auc, best_step = -float("inf"), 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    window: list[tuple[float, float, float]] = []
    checkpoints: list[dict] = []
    save_every = config.training.save_every if checkpoint_dir is not None else 0
    if save_every:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    task = progress.task("training", config.training.n_steps) if progress else None
    started = time.time()

    for step in range(1, config.training.n_steps + 1):
        model.train()
        batch = sampler.sample(config.training.batch_size)
        for origin, n in zip(*np.unique(batch.origins, return_counts=True)):
            origin_counts[str(origin)] = origin_counts.get(str(origin), 0) + int(n)
        vectors = forward_graphs(model, [dataset.graphs[i] for i in batch.flat])
        x, y = reshape_and_split_tensor(vectors, 2)
        labels = torch.from_numpy(batch.labels).float().to(device)

        loss = pairwise_loss(x, y, labels, loss_type="margin",
                             margin=config.training.margin).mean()
        # Keeps the graph vectors from drifting off to large norms, where the
        # margin becomes meaningless.
        loss = loss + config.training.graph_vec_regularizer_weight * 0.5 * (vectors ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(model.parameters(), config.training.clip_value)
        optimizer.step()

        with torch.no_grad():
            sim = -euclidean_distance(x, y)
            is_pos = labels > 0
            window.append((
                float(loss),
                float(sim[is_pos].mean()) if is_pos.any() else float("nan"),
                float(sim[~is_pos].mean()) if (~is_pos).any() else float("nan"),
            ))

        if step % config.training.eval_every == 0 or step == config.training.n_steps:
            mean = np.nanmean(np.asarray(window), axis=0)
            window.clear()
            history.steps.append(step)
            history.loss.append(float(mean[0]))
            history.sim_pos.append(float(mean[1]))
            history.sim_neg.append(float(mean[2]))

            auc = roc_auc(evaluate_pairs(model, dataset.graphs, val_pairs), val_pairs.labels)
            history.eval_steps.append(step)
            history.val_auc.append(auc)
            if auc > best_auc:
                best_auc, best_step = auc, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if progress:
                progress.note(
                    f"  step {step:>6}  loss {mean[0]:.4f}  "
                    f"sim+ {mean[1]:.3f}  sim- {mean[2]:.3f}  val_auc {auc:.4f}"
                )
        if save_every and step % save_every == 0:
            path = checkpoint_dir / f"step{step:07d}.pt"
            torch.save({"step": step, "state_dict": model.state_dict()}, path)
            checkpoints.append({
                "step": step, "file": path.name,
                "val_auc": history.val_auc[-1] if history.eval_steps
                and history.eval_steps[-1] == step else None,
            })
        if task:
            task.update()

    if task:
        task.close()

    # Report the best checkpoint, not the last one: with sampled pairs the
    # final step is an arbitrary draw.
    model.load_state_dict(best_state)
    return TrainResult(
        model=model, history=history, best_val_auc=float(best_auc),
        best_step=best_step, val_pairs=val_pairs, elapsed_s=time.time() - started,
        sampler=sampler.describe(), pair_origins=dict(sorted(origin_counts.items())),
        checkpoints=checkpoints,
    )
