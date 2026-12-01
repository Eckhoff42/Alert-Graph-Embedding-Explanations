"""Turning saved alert graphs into tensors the GMN model can eat.

Three jobs: load one or more runs' pickles, encode every graph once into flat
numpy arrays, and carve the set into train/val/test *by graph* -- never by
pair, which would leak the same graph into two splits through its partners.

Several runs can be pooled into one dataset, but only if they were built in the
same feature space: every graph keeps the scenario it came from, and loading
refuses outright when the node schema fingerprints disagree. That is what makes
the cross-scenario split (`split_by_scenario`) meaningful -- held-out scenarios
are whole files the model has never seen, not a random slice of one.
"""

from __future__ import annotations

import collections
import gc
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

from ..io import load_payload
from ._gmn import GraphData
from .config import BENIGN, DataConfig

SplitName = str


def resolve_graph_file(path: str | Path, preset: str = "minimal") -> Path:
    """Accept either a run directory or the pickle inside it."""
    path = Path(path)
    if path.is_dir():
        for name in (f"graphs_{preset}.pkl.gz", f"graphs_{preset}.pkl"):
            candidate = path / name
            if candidate.exists():
                return candidate
        found = sorted(path.glob("graphs_*.pkl*"))
        if found:
            return found[0]
        raise FileNotFoundError(
            f"no graphs_*.pkl.gz in {path} -- was the build run with --save-graphs?"
        )
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def scenario_name(path: str | Path) -> str:
    """Which AIT scenario a build run came from, e.g. `russellmitchell`.

    Read from the build's own `report.json`, because a run directory can be
    named anything (`--run-name`); the directory name is only the fallback.
    """
    path = Path(path)
    run_dir = path if path.is_dir() else path.parent
    report = run_dir / "report.json"
    if report.exists():
        try:
            source = json.loads(report.read_text()).get("dataset", {}).get("path")
        except (OSError, ValueError, TypeError):
            source = None
        if source:
            return Path(source).name.split(".")[0]
    name = run_dir.name
    if "__" in name:
        name = name.split("__")[1]
    return name.split(".")[0]


@dataclass(slots=True)
class EncodedGraph:
    """One graph, flattened once so training never touches networkx again."""

    x: np.ndarray          # [n_nodes, node_dim] float32
    edge_attr: np.ndarray  # [n_edges, edge_dim] float32
    src: np.ndarray        # [n_edges] int64
    dst: np.ndarray        # [n_edges] int64
    y: str
    # The builder's own id, kept so a point in a plot can be traced back to the
    # row in `graphs_<preset>.csv` it came from.
    graph_id: int = -1
    # Which scenario file this graph was built from. Empty for a single-source
    # dataset, where there is nothing to distinguish.
    scenario: str = ""

    @property
    def n_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def n_edges(self) -> int:
        return self.src.shape[0]


def encode_graph(graph: nx.DiGraph) -> EncodedGraph:
    """Flatten one `nx.DiGraph` built by `alertgraph.builder`.

    Node ids are `0..n-1` by construction (the builder relabels in
    chronological order), which is what lets the feature matrix be stacked in
    id order and the edge indices be used unshifted.
    """
    n = graph.number_of_nodes()
    nodes = sorted(graph.nodes)
    if nodes != list(range(n)):
        raise ValueError(
            f"expected node ids 0..{n - 1}, got {nodes[:5]}... -- "
            "these graphs did not come from alertgraph.builder"
        )
    try:
        x = np.stack([graph.nodes[i]["x"] for i in nodes]).astype(np.float32, copy=False)
    except KeyError as exc:
        raise ValueError(
            "graphs carry no node vectors; rebuild without --no-vectorise"
        ) from exc

    src, dst, attrs = [], [], []
    for u, v, data in graph.edges(data=True):
        src.append(u)
        dst.append(v)
        attrs.append(data["edge_attr"])
    edge_dim = len(attrs[0]) if attrs else 11
    edge_attr = (
        np.stack(attrs).astype(np.float32, copy=False)
        if attrs else np.zeros((0, edge_dim), np.float32)
    )
    return EncodedGraph(
        x=x,
        edge_attr=edge_attr,
        src=np.asarray(src, dtype=np.int64),
        dst=np.asarray(dst, dtype=np.int64),
        y=str(graph.graph.get("y", "unknown")),
        graph_id=int(graph.graph.get("graph_id", -1)),
    )


@dataclass(slots=True)
class Dataset:
    """An encoded graph set plus where it came from."""

    graphs: list[EncodedGraph]
    labels: np.ndarray            # [n] of str
    scenarios: np.ndarray         # [n] of str; "" for a single unnamed source
    node_dim: int
    edge_dim: int
    sources: list[Path]
    fingerprint: str | None
    preset: str | None

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def source(self) -> Path:
        """The first source, for the single-file case that only ever has one."""
        return self.sources[0]

    @property
    def scenario_names(self) -> list[str]:
        return sorted({s for s in self.scenarios.tolist() if s})

    def label_counts(self) -> dict[str, int]:
        return dict(collections.Counter(self.labels.tolist()))

    def scenario_label_counts(self) -> dict[str, dict[str, int]]:
        """`{scenario: {label: n}}`, which is what the split tables are built from."""
        out: dict[str, dict[str, int]] = {}
        for scenario, label in zip(self.scenarios.tolist(), self.labels.tolist()):
            out.setdefault(scenario, {})
            out[scenario][label] = out[scenario].get(label, 0) + 1
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def load_dataset(
    path: str | Path | Sequence[str | Path],
    config: DataConfig,
    *,
    preset: str = "minimal",
    rng: np.random.Generator | None = None,
    progress=None,
) -> Dataset:
    """Load, subsample and encode one build run -- or several, pooled.

    Subsampling happens *before* encoding, and the caps in `DataConfig` are
    applied **per source**: `max_benign` on a pooled dataset means "this many
    benign graphs from each scenario", not a global budget that harrison's
    47,000 benign graphs would swallow whole.

    Every source is dropped from memory as soon as its graphs are encoded; the
    pickles unpickle to full networkx graphs and several scenarios at once do
    not fit comfortably.
    """
    rng = rng or np.random.default_rng(0)
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    if not paths:
        raise ValueError("no graph source given")
    files = [resolve_graph_file(p, preset) for p in paths]
    named = len(files) > 1

    encoded: list[EncodedGraph] = []
    fingerprints: dict[str | None, list[str]] = {}
    presets: set[str | None] = set()
    seen_labels: set[str] = set()

    for source, file in zip(paths, files):
        payload = load_payload(file)
        fingerprints.setdefault(payload.get("node_schema_fingerprint"), []).append(str(file))
        presets.add(payload.get("preset"))
        graphs: list[nx.DiGraph] = payload["graphs"]
        scenario = scenario_name(source) if named else ""

        labels = np.asarray([str(g.graph.get("y", "unknown")) for g in graphs])
        seen_labels.update(labels.tolist())
        keep = _subsample(labels, graphs, config, rng)
        label = f"encoding {scenario}" if scenario else "encoding graphs"
        task = progress.task(label, len(keep)) if progress else None
        for i in keep:
            graph = encode_graph(graphs[i])
            graph.scenario = scenario
            encoded.append(graph)
            if task:
                task.update()
        if task:
            task.close()
        # The pickle holds every graph in the scenario, not just the kept ones.
        del payload, graphs
        gc.collect()

    if len(fingerprints) > 1:
        detail = "\n".join(
            f"  {fp or 'unknown'}: {', '.join(names)}"
            for fp, names in sorted(fingerprints.items(), key=lambda kv: str(kv[0]))
        )
        raise ValueError(
            "these runs were not built in the same node feature space, so their "
            "vectors mean different things and cannot be pooled:\n" + detail +
            "\nFit one schema (`alertgraph fit-schema ... -o schema.json`) and "
            "rebuild each scenario with `--node-schema schema.json`."
        )
    # A misspelt class would otherwise be excluded silently, i.e. not at all.
    unknown = sorted(set(config.exclude_classes) - seen_labels)
    if unknown:
        raise ValueError(
            f"excluded class(es) not present in the loaded runs: {', '.join(unknown)}; "
            f"available: {', '.join(sorted(seen_labels))}"
        )
    if not encoded:
        raise ValueError(f"no graphs survived subsampling in {', '.join(map(str, files))}")

    widths = {g.x.shape[1] for g in encoded}
    if len(widths) > 1:
        raise ValueError(f"node vectors have mixed widths: {sorted(widths)}")

    return Dataset(
        graphs=encoded,
        labels=np.asarray([g.y for g in encoded]),
        scenarios=np.asarray([g.scenario for g in encoded]),
        node_dim=encoded[0].x.shape[1],
        edge_dim=encoded[0].edge_attr.shape[1],
        sources=files,
        fingerprint=next(iter(fingerprints)),
        preset=next(iter(presets)) if len(presets) == 1 else None,
    )


def _subsample(
    labels: np.ndarray,
    graphs: list[nx.DiGraph],
    config: DataConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Drop excluded classes, cap the benign population (and optionally each attack class)."""
    sizes = np.asarray([g.number_of_nodes() for g in graphs])
    eligible = np.ones(len(graphs), dtype=bool)
    if config.max_nodes is not None:
        eligible &= sizes <= config.max_nodes

    keep: list[np.ndarray] = []
    for label in sorted(set(labels.tolist())):
        if label in config.exclude_classes:
            continue
        idx = np.flatnonzero((labels == label) & eligible)
        cap = config.max_benign if label == BENIGN else config.max_attack
        if cap is not None and len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(np.sort(idx))
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, dtype=int)


# --------------------------------------------------------------------------
# splitting


@dataclass(slots=True)
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    # Classes in test that training never saw. Reported on their own.
    unseen_classes: tuple[str, ...]
    # The subset of those excluded from macro averages. Not the same thing: a
    # class of two graphs is an anecdote and would swing a macro mean for
    # reasons that have nothing to do with the model, but a class the model
    # never trained on that still has hundreds of held-out graphs is the most
    # interesting number on the page and stays in.
    macro_exclude: tuple[str, ...] = ()
    # Whole scenarios held out of training, when the split was cut that way.
    holdout_scenarios: tuple[str, ...] = ()

    @property
    def by_scenario(self) -> bool:
        return bool(self.holdout_scenarios)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}


def split_graphs(labels: np.ndarray, config: DataConfig, seed: int) -> Splits:
    """Stratified split *by graph*, seeded.

    A class with fewer than `min_class_size` members cannot put at least one
    graph in each of three splits, so it goes to test whole rather than
    producing a train fold of one graph that can never form a positive pair.
    """
    rng = np.random.default_rng(seed)
    train, val, test, unseen = [], [], [], []

    for label in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        if len(idx) < config.min_class_size:
            unseen.append(label)
            test.append(idx)
            continue
        n_train = max(1, int(round(len(idx) * config.train_frac)))
        n_val = max(1, int(round(len(idx) * config.val_frac)))
        # Never let rounding starve the test fold.
        n_train = min(n_train, len(idx) - 2)
        n_val = min(n_val, len(idx) - n_train - 1)
        train.append(idx[:n_train])
        val.append(idx[n_train:n_train + n_val])
        test.append(idx[n_train + n_val:])

    def merge(parts):
        return np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=int)

    return Splits(merge(train), merge(val), merge(test), tuple(unseen),
                  macro_exclude=tuple(unseen))


def split_by_scenario(
    scenarios: np.ndarray,
    labels: np.ndarray,
    holdout: Sequence[str],
    config: DataConfig,
    seed: int,
) -> Splits:
    """Test is whole scenarios; train and val are stratified over the rest.

    This is the harder question than `split_graphs` asks. A random split by
    graph puts graphs from the same file -- often the same attack, minutes
    apart, against the same hosts and IPs -- on both sides of the line, so a
    model can score well by recognising the scenario rather than the activity.
    Holding out entire scenarios removes that route: at test time every host,
    every IP and every user is one the model has never seen.

    Train and val still come from the same six files, so val is only a
    checkpoint-selection signal, not an estimate of held-out performance. The
    test numbers are the ones to read.
    """
    holdout = tuple(dict.fromkeys(holdout))
    if not holdout:
        raise ValueError(
            "split_by_scenario needs at least one scenario to hold out; "
            "use split_graphs for a random split by graph"
        )
    known = set(scenarios.tolist())
    missing = [s for s in holdout if s not in known]
    if missing:
        raise ValueError(
            f"held-out scenario(s) not present in the loaded runs: {', '.join(missing)}; "
            f"available: {', '.join(sorted(known))}"
        )
    if len(holdout) >= len(known):
        raise ValueError("every scenario was held out, leaving nothing to train on")

    rng = np.random.default_rng(seed)
    is_holdout = np.isin(scenarios, np.asarray(holdout))
    test = np.flatnonzero(is_holdout)
    pool = np.flatnonzero(~is_holdout)

    # train_frac and val_frac describe a three-way split; here test is already
    # decided by the file boundary, so the two are renormalised over what is
    # left rather than silently discarding the remainder.
    frac = config.train_frac / (config.train_frac + config.val_frac)
    train, val = [], []
    for label in sorted(set(labels[pool].tolist())):
        idx = pool[labels[pool] == label]
        rng.shuffle(idx)
        if len(idx) < 2:
            # One graph cannot be in both folds. It goes to train, where it can
            # still serve as a negative even though it can never form a positive.
            train.append(idx)
            continue
        n_train = min(max(1, int(round(len(idx) * frac))), len(idx) - 1)
        train.append(idx[:n_train])
        val.append(idx[n_train:])

    def merge(parts):
        return np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=int)

    train, val = merge(train), merge(val)
    trained_classes = set(labels[train].tolist())
    test_classes = set(labels[test].tolist())
    unseen = tuple(sorted(test_classes - trained_classes))
    # Only the anecdotes are kept out of the macro averages.
    exclude = tuple(c for c in unseen
                    if int((labels[test] == c).sum()) < config.min_class_size)
    return Splits(train, val, test, unseen,
                  macro_exclude=exclude, holdout_scenarios=holdout)


# --------------------------------------------------------------------------
# standardisation


@dataclass(slots=True)
class FeatureStats:
    """Per-dimension mean/std, fitted on the training split only.

    Node vectors mix one-hot blocks with `log1p` counters and `rule_level`;
    left raw, the counters dominate the encoder's first linear layer.
    """

    node_mean: np.ndarray
    node_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray

    # A column the training split never varies in is divided by 1, not by a
    # tiny epsilon. Most of these vectors are one-hot over fitted vocabularies,
    # so a value that happens to be absent from train is common -- and scaling
    # it by 1/1e-6 would turn a single held-out alert into a coordinate of 1e6
    # that swamps every distance in the space.
    MIN_STD = 1e-3

    @classmethod
    def _scale(cls, values: np.ndarray) -> np.ndarray:
        std = values.std(0)
        return np.where(std < cls.MIN_STD, 1.0, std)

    @classmethod
    def fit(cls, graphs: list[EncodedGraph], indices: np.ndarray) -> "FeatureStats":
        x = np.concatenate([graphs[i].x for i in indices]) if len(indices) else np.zeros((1, 1), np.float32)
        e = [graphs[i].edge_attr for i in indices if graphs[i].n_edges]
        e = np.concatenate(e) if e else np.zeros((1, graphs[0].edge_attr.shape[1]), np.float32)
        return cls(
            node_mean=x.mean(0), node_std=cls._scale(x),
            edge_mean=e.mean(0), edge_std=cls._scale(e),
        )

    def apply(self, graph: EncodedGraph) -> EncodedGraph:
        return EncodedGraph(
            x=((graph.x - self.node_mean) / self.node_std).astype(np.float32),
            edge_attr=((graph.edge_attr - self.edge_mean) / self.edge_std).astype(np.float32),
            src=graph.src, dst=graph.dst, y=graph.y, graph_id=graph.graph_id,
            scenario=graph.scenario,
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        np.savez(path, node_mean=self.node_mean, node_std=self.node_std,
                 edge_mean=self.edge_mean, edge_std=self.edge_std)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FeatureStats":
        with np.load(path) as data:
            return cls(data["node_mean"], data["node_std"],
                       data["edge_mean"], data["edge_std"])


def standardise(dataset: Dataset, stats: FeatureStats) -> Dataset:
    """A copy of `dataset` with every graph z-scored in place of the raw one."""
    scaled = [stats.apply(g) for g in dataset.graphs]
    return Dataset(scaled, dataset.labels, dataset.scenarios, dataset.node_dim,
                   dataset.edge_dim, dataset.sources, dataset.fingerprint,
                   dataset.preset)


# --------------------------------------------------------------------------
# batching


def collate(graphs: list[EncodedGraph]) -> GraphData:
    """Pack graphs into one disconnected graph, as GMN's model expects.

    Node indices are offset by the running node count so each graph's edges
    stay inside it; `graph_idx` is what the aggregator segments on.
    """
    offsets = np.cumsum([0] + [g.n_nodes for g in graphs])
    return GraphData(
        from_idx=np.concatenate([g.src + off for g, off in zip(graphs, offsets)])
        if graphs else np.zeros(0, np.int64),
        to_idx=np.concatenate([g.dst + off for g, off in zip(graphs, offsets)])
        if graphs else np.zeros(0, np.int64),
        node_features=np.concatenate([g.x for g in graphs]),
        edge_features=np.concatenate([g.edge_attr for g in graphs]),
        graph_idx=np.repeat(np.arange(len(graphs)), [g.n_nodes for g in graphs]),
        n_graphs=len(graphs),
    )


def to_tensors(batch: GraphData):
    """`GraphData` of numpy -> the six positional arguments the model takes."""
    import torch

    return (
        torch.from_numpy(np.ascontiguousarray(batch.node_features)),
        torch.from_numpy(np.ascontiguousarray(batch.edge_features)),
        torch.from_numpy(batch.from_idx).long(),
        torch.from_numpy(batch.to_idx).long(),
        torch.from_numpy(batch.graph_idx).long(),
        batch.n_graphs,
    )
