"""Figures for a training run.

matplotlib is imported lazily and forced onto Agg, matching `alertgraph.plots`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import BENIGN

PLOT_SPECS = ("pca_embeddings", "pair_distance_hist", "training_curves",
              "class_distance_matrix", "confusion_1nn")
# Only drawn when the run pooled several scenario files.
SCENARIO_PLOT_SPECS = ("pair_distance_by_origin", "scenario_metrics")
# Only drawn when the training corpus was scored as a gallery.
GALLERY_PLOT_SPECS = ("gallery_confusion", "gallery_detection_ap")

# Benign is drawn in grey and everything else gets a saturated colour, so the
# 98%-of-the-corpus background never competes with the few hundred attacks.
BENIGN_COLOR = "#c9ccd1"
ATTACK_CMAP = "tab10"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    _plt().close(fig)
    return path


def attack_colors(classes) -> dict[str, tuple]:
    plt = _plt()
    attacks = [c for c in classes if c != BENIGN]
    cmap = plt.get_cmap(ATTACK_CMAP)
    return {c: cmap(i % cmap.N) for i, c in enumerate(attacks)}


def fit_pca(embeddings: np.ndarray, n_components: int = 2):
    """PCA on the embedding matrix; returns coordinates and explained variance."""
    from sklearn.decomposition import PCA

    n = min(n_components, *embeddings.shape)
    pca = PCA(n_components=n, random_state=0)
    coords = pca.fit_transform(embeddings)
    return coords, pca.explained_variance_ratio_


def _robust_limits(ax, coords: np.ndarray, pad: float = 0.06) -> None:
    """Frame the bulk of the points, not the furthest one.

    Embedding norms here have a long tail, and one graph parked at 10,000 will
    otherwise squeeze every other point into a single pixel.
    """
    if len(coords) < 8:
        return
    for axis, setter in ((0, ax.set_xlim), (1, ax.set_ylim)):
        low, high = np.percentile(coords[:, axis], [0.5, 99.5])
        if not np.isfinite([low, high]).all() or high <= low:
            continue
        margin = (high - low) * pad
        setter(low - margin, high + margin)


def plot_pca(
    embeddings: np.ndarray,
    labels: np.ndarray,
    path: Path,
    *,
    title: str = "Graph embeddings (PCA)",
) -> Path:
    """The requested PCA view, in two panels.

    Left: everything, with benign as a grey underlay. Right: attacks only, on
    their own PCA, because the benign cloud otherwise sets the axis scale and
    squashes the attack structure into a few pixels.
    """
    plt = _plt()
    classes = sorted(set(labels.tolist()))
    colors = attack_colors(classes)
    attack_mask = labels != BENIGN

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    coords, variance = fit_pca(embeddings)
    ax = axes[0]
    if (~attack_mask).any():
        ax.scatter(*coords[~attack_mask].T, s=6, c=BENIGN_COLOR,
                   label=f"benign (n={int((~attack_mask).sum())})",
                   zorder=1, linewidths=0, rasterized=True)
    for cls in classes:
        if cls == BENIGN:
            continue
        rows = labels == cls
        ax.scatter(*coords[rows].T, s=26, color=colors[cls], zorder=2,
                   edgecolors="white", linewidths=0.4,
                   label=f"{cls} (n={int(rows.sum())})")
    _robust_limits(ax, coords)
    ax.set_title("all test graphs (axes clipped to the 0.5-99.5 percentile)")
    ax.set_xlabel(f"PC1 ({variance[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1%} var)" if len(variance) > 1 else "PC2")
    ax.legend(fontsize=7, markerscale=1.4, loc="best", framealpha=0.9)

    ax = axes[1]
    if attack_mask.sum() >= 2:
        sub_coords, sub_variance = fit_pca(embeddings[attack_mask])
        sub_labels = labels[attack_mask]
        for cls in classes:
            if cls == BENIGN:
                continue
            rows = sub_labels == cls
            if not rows.any():
                continue
            ax.scatter(*sub_coords[rows].T, s=34, color=colors[cls],
                       edgecolors="white", linewidths=0.4, label=f"{cls} (n={int(rows.sum())})")
            # A centroid cross only says something once there are a few points
            # behind it, and labelling singletons just buries the data.
            if rows.sum() >= 3:
                ax.scatter(*sub_coords[rows].mean(0), marker="X", s=150,
                           color=colors[cls], edgecolors="black", linewidths=0.8, zorder=3)
        ax.legend(fontsize=7, markerscale=1.2, loc="best", framealpha=0.9)
        _robust_limits(ax, sub_coords)
        ax.set_xlabel(f"PC1 ({sub_variance[0]:.1%} var)")
        ax.set_ylabel(f"PC2 ({sub_variance[1]:.1%} var)" if len(sub_variance) > 1 else "PC2")
    ax.set_title("attack graphs only (own PCA)")

    fig.suptitle(title)
    return _save(fig, path)


def plot_pair_distances(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray,
                        path: Path, *, margin: float = 1.0) -> Path:
    """Distances for positive vs negative test pairs.

    If these two distributions overlap, nothing downstream means anything, so
    this is the first figure to look at.
    """
    plt = _plt()
    distances = -scores
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positive = labels > 0

    groups = [
        (positive, "same attack class (+1)", "#2a9d5c"),
        ((~positive) & (kinds == "benign_attack"), "benign vs attack (-1)", "#c0392b"),
        ((~positive) & (kinds == "attack_attack"), "attack vs other attack (-1)", "#e08a1e"),
    ]
    finite = distances[np.isfinite(distances)]
    upper = np.percentile(finite, 99.5) if len(finite) else 1.0
    bins = np.linspace(0, max(upper, margin * 2), 60)
    for mask, label, color in groups:
        if mask.any():
            ax.hist(distances[mask], bins=bins, alpha=0.6, color=color,
                    label=f"{label}  n={int(mask.sum())}", density=True)
    ax.axvline(1.0 - margin, color="black", ls="--", lw=1,
               label=f"margin threshold (d = {1.0 - margin:g})")
    # Positives pile up at zero while negatives run out to the far tail; on a
    # linear axis the spike is all you can see.
    ax.set_yscale("log")
    ax.set_xlabel("squared euclidean distance between graph embeddings")
    ax.set_ylabel("density (log scale)")
    ax.set_title("Test pair distances by pair type")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_training_curves(history: dict, path: Path) -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["steps"], history["loss"], color="#2c3e50")
    axes[0].set_title("pairwise margin loss")
    axes[0].set_xlabel("step")

    axes[1].plot(history["steps"], history["sim_pos"], label="same attack (+1)", color="#2a9d5c")
    axes[1].plot(history["steps"], history["sim_neg"], label="cross label (-1)", color="#c0392b")
    axes[1].set_title("mean similarity (= -distance)")
    axes[1].set_xlabel("step")
    axes[1].legend(fontsize=8)

    axes[2].plot(history["eval_steps"], history["val_auc"], color="#2471a3", marker="o", ms=3)
    axes[2].axhline(0.5, color="grey", ls="--", lw=1, label="chance")
    axes[2].set_ylim(0.4, 1.02)
    axes[2].set_title("validation pair AUC")
    axes[2].set_xlabel("step")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    return _save(fig, path)


def plot_distance_matrix(geometry: dict, path: Path) -> Path:
    plt = _plt()
    classes = geometry["classes"]
    matrix = np.asarray(geometry["distance_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(classes), 0.9 + 0.55 * len(classes)))
    image = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_title("mean pairwise distance between classes")
    fig.colorbar(image, ax=ax, shrink=0.85)
    return _save(fig, path)


def plot_confusion(knn: dict, path: Path, *, title: str | None = None,
                   xlabel: str = "1-NN predicted", ylabel: str = "true") -> Path:
    plt = _plt()
    classes = knn["classes"]
    matrix = np.asarray(knn["confusion"], dtype=float)
    # Row-normalise: benign outnumbers every attack by two orders of magnitude,
    # so raw counts would show one bright cell and nothing else.
    totals = matrix.sum(1, keepdims=True)
    normalised = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)

    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(classes), 0.9 + 0.55 * len(classes)))
    ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if normalised[i, j] > 0.5 else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or
                 f"1-NN leave-one-out (acc {knn['accuracy']:.3f}, "
                 f"macro-F1 {knn['macro_f1']:.3f})")
    return _save(fig, path)


# --------------------------------------------------------------------------
# matching against the training corpus


def plot_gallery_confusion(gallery_knn: dict, path: Path) -> Path:
    """What an incoming graph is labelled, when the gallery is the training set.

    The same drawing as `confusion_1nn` over a different question: rows are the
    held-out graph's true class, columns the class of its nearest neighbours in
    the labelled training corpus. A column with no row is a class the lookup
    hands out but never gets right.
    """
    k = gallery_knn.get("best_k", "knn1").removeprefix("knn")
    attack_f1 = gallery_knn.get("attack_macro_f1", float("nan"))
    neighbours = "nearest training graph" + ("" if k == "1" else "s")
    return plot_confusion(
        gallery_knn, path,
        title=f"{k}-NN against the training corpus "
              f"(acc {gallery_knn['accuracy']:.3f}, attack macro-F1 {attack_f1:.3f})",
        xlabel=f"predicted by the {k} {neighbours}",
    )


def plot_gallery_detection(per_space: dict[str, dict], path: Path) -> Path:
    """One detector per known attack class: distance to the nearest known C.

    The base rate is drawn on every row and is the whole point of the figure.
    These classes span three orders of magnitude of prevalence, so an average
    precision of 0.05 is a failure for one class and a 100x lift for another,
    and a bar chart without the reference cannot tell you which.
    """
    plt = _plt()
    trained = (per_space.get("trained") or {}).get("detection", {})
    rival = (per_space.get("meanpool") or {}).get("detection", {})
    entries = trained.get("per_class") or {}
    if not entries:
        return None

    classes = sorted(entries, key=lambda c: -(entries[c].get("n_positive") or 0))
    y = np.arange(len(classes))

    def pick(block, key):
        return [((block.get("per_class") or {}).get(c, {}).get(key) or 0.0)
                for c in classes]

    fig, ax = plt.subplots(figsize=(7.4, 1.1 + 0.42 * len(classes)))
    ax.barh(y - 0.2, pick(trained, "average_precision"), height=0.38,
            color="#2471a3", label="trained GEN")
    if rival:
        ax.barh(y + 0.2, pick(rival, "average_precision"), height=0.38,
                color="#c9ccd1", label="mean-pooled")
    for i, cls in enumerate(classes):
        entry = entries[cls]
        ax.plot([entry.get("base_rate") or 0.0], [i], marker="|", markersize=16,
                color="#b03a2e", linestyle="none",
                label="base rate" if i == 0 else None)
        if not entry.get("scored"):
            ax.axhspan(i - 0.45, i + 0.45, color="#000000", alpha=0.045, zorder=0)

    unscored = [c for c in classes if not entries[c].get("scored")]
    ax.set_yticks(y, [f"{c}  (n={entries[c].get('n_positive', 0)})" for c in classes],
                  fontsize=9)
    ax.set_xlabel("average precision")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    title = "Distance to the nearest known class, as a detector"
    if unscored:
        title += (f"\nshaded: under {trained.get('min_support', 5)} held-out graphs, "
                  "left out of the macro")
    ax.set_title(title, fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------
# cross-scenario figures


def plot_pair_distances_by_origin(
    scores: np.ndarray, labels: np.ndarray, origins: np.ndarray, path: Path,
) -> Path:
    """The same-file and cross-file pair distances, side by side.

    Read the two panels against each other, not each on its own. Similar
    separation in both means the model is keyed on the activity; a clean
    same-file panel beside a muddy cross-file one means it is keyed on the
    estate -- the shared IPs and hostnames inside a file -- and will not carry
    to a network it has not seen.
    """
    plt = _plt()
    distances = -scores
    panels = [(o, origins == o) for o in ("same_file", "cross_file")]
    panels = [(o, m) for o, m in panels if m.any()]
    if not panels:
        panels = [("all pairs", np.ones(len(distances), bool))]

    finite = distances[np.isfinite(distances)]
    upper = np.percentile(finite, 99.5) if len(finite) else 1.0
    bins = np.linspace(0, max(upper, 2.0), 50)

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2),
                             sharex=True, sharey=True, squeeze=False)
    positive = labels > 0
    for ax, (origin, mask) in zip(axes[0], panels):
        for sub, name, color in ((positive, "same attack class (+1)", "#2a9d5c"),
                                 (~positive, "different label (-1)", "#c0392b")):
            rows = mask & sub
            if rows.any():
                ax.hist(distances[rows], bins=bins, alpha=0.6, color=color, density=True,
                        label=f"{name}  n={int(rows.sum())}")
        ax.set_yscale("log")
        ax.set_title(origin.replace("_", " "))
        ax.set_xlabel("squared distance between graph embeddings")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("density (log scale)")
    fig.suptitle("Test pair distances: within one scenario vs across two")
    return _save(fig, path)


def plot_scenario_metrics(per_scenario: dict[str, dict], path: Path,
                          *, baseline: dict[str, dict] | None = None) -> Path:
    """Detection AP and retrieval mAP recomputed inside each held-out scenario.

    The spread across scenarios is the point: one number pooled over every
    held-out file hides whether the model works everywhere or works on one
    estate and carries the average.
    """
    plt = _plt()
    baseline = baseline or {}
    scenarios = sorted(per_scenario)
    metrics = [
        ("detection AP", lambda e: e.get("detection", {}).get("average_precision")),
        ("macro mAP", lambda e: e.get("retrieval", {}).get("macro_map")),
        ("macro P@1", lambda e: e.get("retrieval", {}).get("macro_p_at_1")),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 3.8),
                             squeeze=False)
    y = np.arange(len(scenarios))
    for ax, (title, pick) in zip(axes[0], metrics):
        trained = [pick(per_scenario[s]) or 0.0 for s in scenarios]
        rival = [pick(baseline.get(s, {})) or 0.0 for s in scenarios]
        ax.barh(y - 0.2, trained, height=0.38, color="#2471a3", label="trained GEN")
        if baseline:
            ax.barh(y + 0.2, rival, height=0.38, color="#c9ccd1", label="mean-pooled")
        ax.set_yticks(y, scenarios, fontsize=9)
        ax.set_xlim(0, max(1.0, max(trained + rival) * 1.1))
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Held-out scenarios, scored one file at a time")
    return _save(fig, path)
