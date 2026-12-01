"""Evaluation of a learned alert-graph embedding space.

Five questions, in increasing order of how much they tell you:

1. Does the pairwise objective hold on held-out pairs? (pair AUC)
2. Is the held-out split internally tidy -- given an attack graph, does the
   space retrieve others of its kind from the same split? (precision@k, mAP,
   macro-averaged, because the classes span 1 to 353)
3. Can the space separate attack from benign at all? (detection AP)
4. **Does an incoming graph land on its counterparts in the labelled training
   corpus?** (the `gallery_*` functions)
5. Does any of it beat not training? (untrained model, mean-pooled features)

Question 4 is the one the model exists for and the only one shaped like
inference: at inference there is no held-out split to compare against, there is
the training corpus with its known labels and one incoming graph. Questions 2
and 3 are diagnostics of the geometry -- they can look healthy while 4 fails,
because a split whose classes cluster tightly among themselves need not cluster
onto the training graphs of the same class.

Question 5 is not a formality either. The graphs here have a median of 2-3
nodes, so mean-pooling the node vectors is a genuinely strong baseline and the
trained model has to be measured against it, not against zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import BENIGN
from .pairs import PairBatch


def pairwise_distances(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Squared Euclidean distances, the quantity the margin loss is written in."""
    b = a if b is None else b
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


# --------------------------------------------------------------------------
# 1. the training objective, on held-out pairs


def pair_metrics(scores: np.ndarray, batch: PairBatch, margin: float = 1.0) -> dict:
    """Pair AUC overall and split by which rule produced the negative.

    The split matters: a model can separate benign from attack perfectly while
    piling every attack class on top of every other, and the overall number
    would hide that.
    """
    from sklearn.metrics import roc_auc_score

    def auc(mask: np.ndarray) -> float:
        y = (batch.labels[mask] > 0).astype(int)
        if y.min() == y.max():
            return float("nan")
        return float(roc_auc_score(y, scores[mask]))

    positive = batch.labels > 0
    # The margin loss wants similarity (= -distance) above `1 - margin` for
    # positives and below it for negatives.
    threshold = 1.0 - margin
    predicted = np.where(scores > threshold, 1, -1)

    out = {
        "auc_all": auc(np.ones(len(batch), bool)),
        "accuracy_at_margin": float((predicted == batch.labels).mean()),
        "mean_dist_positive": float(-scores[positive].mean()),
        "mean_dist_negative": float(-scores[~positive].mean()),
        "n_pairs": int(len(batch)),
    }
    for kind in ("benign_attack", "attack_attack"):
        mask = positive | (batch.kinds == kind)
        out[f"auc_vs_{kind}"] = auc(mask)
        out[f"n_{kind}"] = int((batch.kinds == kind).sum())

    # Same question asked separately of pairs drawn inside one scenario file and
    # of pairs drawn across two. The cross-file number is the one that says
    # whether the model learned the activity rather than the estate: the two
    # graphs share no host, no IP and no user, so nothing but the shape and
    # content of the alerts can link them.
    for origin in ("same_file", "cross_file"):
        mask = batch.origins == origin
        n = int(mask.sum())
        out[f"n_{origin}"] = n
        if n:
            out[f"auc_{origin}"] = auc(mask)
            out[f"mean_dist_positive_{origin}"] = (
                float(-scores[mask & positive].mean()) if (mask & positive).any()
                else float("nan"))
            out[f"mean_dist_negative_{origin}"] = (
                float(-scores[mask & ~positive].mean()) if (mask & ~positive).any()
                else float("nan"))
    return out


# --------------------------------------------------------------------------
# 2. retrieval


def retrieval_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5),
    macro_exclude: frozenset[str] = frozenset(),
) -> dict:
    """For each attack graph, how well does its neighbourhood match its class?

    Queries are attack graphs only; the gallery is every other graph in the
    split, benign included, so a class that merely sits away from benign still
    has to out-rank the other attack classes to score.

    Only the query rows are ranked, and neighbours are carried as integer class
    codes rather than as strings. Both matter once whole scenarios are held out:
    the split is then tens of thousands of graphs rather than a few hundred, and
    a full `n x n` array of 20-character labels runs to several gigabytes.
    """
    classes, codes = np.unique(labels, return_inverse=True)
    queries = np.flatnonzero(labels != BENIGN)

    per_class: dict[str, dict] = {}
    order = np.empty((0, 0), dtype=np.int64)
    if len(queries):
        distances = pairwise_distances(embeddings[queries], embeddings)
        # A query is its own nearest neighbour at distance zero; pushing it to
        # infinity and then dropping the last column removes it from the ranking
        # entirely, which would otherwise add a phantom relevant item to every
        # list and quietly depress mAP.
        distances[np.arange(len(queries)), queries] = np.inf
        order = np.argsort(distances, axis=1, kind="stable")[:, :-1]
        del distances
    neighbour_codes = codes[order] if order.size else order
    row_of_query = {int(q): i for i, q in enumerate(queries)}

    for code, label in enumerate(classes.tolist()):
        if label == BENIGN:
            continue
        rows = np.flatnonzero(labels == label)
        n_relevant = len(rows) - 1
        if n_relevant < 1:
            # A single test graph of this class has nothing to retrieve.
            per_class[label] = {"n_queries": int(len(rows)), "n_relevant": 0}
            continue
        hits = neighbour_codes[[row_of_query[int(r)] for r in rows]] == code
        entry = {"n_queries": int(len(rows)), "n_relevant": int(n_relevant)}
        for k in ks:
            entry[f"p_at_{k}"] = float(hits[:, :k].mean())
        entry["map"] = float(np.mean([_average_precision(row) for row in hits]))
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


def _average_precision(hits: np.ndarray) -> float:
    """AP over one ranked list of booleans."""
    positions = np.flatnonzero(hits)
    if len(positions) == 0:
        return 0.0
    precision = (np.arange(len(positions)) + 1) / (positions + 1)
    return float(precision.mean())


# --------------------------------------------------------------------------
# 3. classification and detection


def knn_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    """Leave-one-out 1-NN over the split, plus a confusion matrix."""
    from sklearn.metrics import confusion_matrix, f1_score

    distances = pairwise_distances(embeddings)
    np.fill_diagonal(distances, np.inf)
    predicted = labels[np.argmin(distances, axis=1)]
    classes = sorted(set(labels.tolist()) | set(predicted.tolist()))
    return {
        "accuracy": float((predicted == labels).mean()),
        "macro_f1": float(f1_score(labels, predicted, labels=classes,
                                   average="macro", zero_division=0)),
        "classes": classes,
        "confusion": confusion_matrix(labels, predicted, labels=classes).tolist(),
    }


def detection_scores(
    test_embeddings: np.ndarray, reference: np.ndarray, k: int = 1
) -> np.ndarray:
    """Suspicion score: minus the mean distance to the `k` nearest known attacks.

    Higher means closer to something already known to be an attack.
    """
    k = max(1, min(k, len(reference)))
    distances = pairwise_distances(test_embeddings, reference)
    return -np.partition(distances, k - 1, axis=1)[:, :k].mean(axis=1)


def detection_metrics(
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
) -> dict:
    """Attack-vs-benign by distance to the nearest known attack.

    Average precision is the number to read, not AUC: benign is ~98% of the
    population, and AUC stays flattering at that imbalance while AP does not.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    reference = train_embeddings[train_labels != BENIGN]
    truth = (test_labels != BENIGN).astype(int)
    if len(reference) == 0 or truth.min() == truth.max():
        return {"available": False}

    base_rate = float(truth.mean())
    out = {"available": True, "base_rate": base_rate,
           "n_reference_attacks": int(len(reference)), "variants": {}}

    # Two flavours of the same detector. k=1 is the obvious one but it is
    # decided by a single reference graph, so one benign graph that happens to
    # sit near one attack scores as highly as a real one; the k=5 mean is the
    # standard way to take that noise out. Both are reported, and both run over
    # every embedding space, so nothing is being cherry-picked.
    for k in (1, min(5, len(reference))):
        if k < 1:
            continue
        scores = detection_scores(test_embeddings, reference, k)
        average_precision = float(average_precision_score(truth, scores))
        out["variants"][f"knn{k}"] = {
            "roc_auc": float(roc_auc_score(truth, scores)),
            "average_precision": average_precision,
            "lift_over_base_rate": float(average_precision / base_rate),
        }

    # Headline numbers come from the best k, which is chosen identically for
    # every space being compared.
    best = max(out["variants"].values(), key=lambda v: v["average_precision"])
    out.update({k: v for k, v in best.items()})
    out["best_k"] = next(k for k, v in out["variants"].items() if v is best)
    return out


# --------------------------------------------------------------------------
# 3b. matching an incoming graph against the labelled training corpus
#
# This is what the model is for. At inference there is no held-out split to
# compare against -- there is the training corpus, whose labels are known, and
# one incoming graph. Everything below asks the same question three ways: given
# a test graph's neighbourhood *in the training corpus*, what does it tell you?
#
# Every metric here comes out of one chunked scan. Three independent functions
# would mean three passes over a distance matrix that is 8,310 x 19,340 on a
# pooled fold -- 1.3 GB in float64, and its argsort another 1.3 GB -- so the
# scan stores per-query statistics once and the metrics are pure aggregation.

GALLERY_CHUNK = 512
GALLERY_TOPK = 8
# Test positives a class needs before its own detector is a measurement rather
# than the rank of one graph. Most classes on this corpus have one or two.
GALLERY_MIN_SUPPORT = 5

# The attack classes the operator actually cares about catching, as opposed
# to the high-volume scanning/cracking noise (cracking, dirb, dnsteal) that
# dominates the macro averages above just by having hundreds of examples.
# Every held-out graph in these classes is precious -- as few as 2 -- so the
# macro over this subset uses `subset_min_support=1` rather than
# `GALLERY_MIN_SUPPORT`: excluding a class here because it only has 2 or 4
# test graphs would exclude most of the classes this metric exists for.
CORE_ATTACK_CLASSES = frozenset({
    "privilege_escalation", "network_scans", "service_scans", "webshell",
    "reverse_shell", "service_stop", "wpscan",
})
# Attack queries ranked at a time. A full ranking is the gallery's width, so
# this is the one place the memory has to be kept deliberately small.
GALLERY_QUERY_BLOCK = 64


@dataclass(slots=True)
class GalleryScan:
    """Per-test-graph statistics from one pass over (test x gallery) distances."""

    gallery_classes: list[str]
    gallery_counts: np.ndarray        # (n_classes,) gallery rows per class
    n_reference: int
    n_reference_attacks: int
    nearest_per_class: np.ndarray     # (n_test, n_classes) squared distance
    topk_index: np.ndarray            # (n_test, topk) rows of the ORIGINAL gallery
    topk_distance: np.ndarray         # (n_test, topk)
    predicted: dict                   # k -> (n_test,) predicted label
    query_rows: np.ndarray            # test rows that are attack queries
    query_ap: np.ndarray              # (n_queries,) AP over the full ranking
    query_p_at: dict                  # k -> (n_queries,) hit rate in the top k

    def take(self, rows: np.ndarray) -> "GalleryScan":
        """The same scan restricted to a subset of the test graphs.

        The gallery is untouched -- only the queries narrow. That is what lets
        one held-out scenario be scored against the whole training corpus
        without recomputing anything.
        """
        rows = np.asarray(rows, dtype=np.int64)
        position = {int(r): i for i, r in enumerate(rows)}
        keep = np.asarray(
            [i for i, q in enumerate(self.query_rows.tolist()) if int(q) in position],
            dtype=np.int64)
        return GalleryScan(
            gallery_classes=self.gallery_classes,
            gallery_counts=self.gallery_counts,
            n_reference=self.n_reference,
            n_reference_attacks=self.n_reference_attacks,
            nearest_per_class=self.nearest_per_class[rows],
            topk_index=self.topk_index[rows],
            topk_distance=self.topk_distance[rows],
            predicted={k: v[rows] for k, v in self.predicted.items()},
            query_rows=np.asarray(
                [position[int(self.query_rows[i])] for i in keep.tolist()],
                dtype=np.int64),
            query_ap=self.query_ap[keep],
            query_p_at={k: v[keep] for k, v in self.query_p_at.items()},
        )


def _vote(neighbour_codes: np.ndarray, distances: np.ndarray,
          classes: np.ndarray) -> np.ndarray:
    """Majority label over k neighbours, ties broken by mean distance.

    Only the tied rows take the slow path -- they are well under 1% in practice
    -- because the vectorised `counts - eps * distance` trick depends on a
    tolerance nobody can justify.
    """
    n_rows, k = neighbour_codes.shape
    if k == 1:
        return classes[neighbour_codes[:, 0]]

    counts = np.zeros((n_rows, len(classes)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_rows)[:, None], neighbour_codes), 1)
    best = counts.argmax(axis=1)
    out = classes[best]

    tied = np.flatnonzero((counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1)
    for row in tied.tolist():
        candidates = np.flatnonzero(counts[row] == counts[row].max())
        means = [distances[row][neighbour_codes[row] == c].mean() for c in candidates]
        out[row] = classes[candidates[int(np.argmin(means))]]
    return out


def gallery_scan(
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5),
    topk: int = GALLERY_TOPK,
    chunk: int = GALLERY_CHUNK,
) -> GalleryScan:
    """One pass over (test x gallery) distances, keeping what every metric needs.

    Distances are taken in float64 even though the stored embeddings are
    float32: `a^2 + b^2 - 2ab` in float32 carries enough relative error at these
    norms to reorder near-ties, and a reordered tie is a different predicted
    class. Chunking is what makes that affordable.
    """
    test_embeddings = np.asarray(test_embeddings, dtype=np.float64)
    test_labels = np.asarray(test_labels)
    gallery = np.asarray(train_embeddings, dtype=np.float64)
    train_labels = np.asarray(train_labels)

    classes, codes = np.unique(train_labels, return_inverse=True)
    # Sorting the gallery by class puts each class in one contiguous block, so
    # the per-class minimum is a single `reduceat` rather than a slice per
    # class -- the same trick `geometry_metrics` plays with `M.T @ D @ M`.
    # `np.unique` cannot produce an empty group, which is the one case
    # `reduceat` gets wrong.
    order = np.argsort(codes, kind="stable")
    gallery = gallery[order]
    sorted_codes = codes[order]
    counts = np.bincount(sorted_codes, minlength=len(classes))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)

    n_test = len(test_embeddings)
    n_gallery = len(gallery)
    ks = tuple(sorted({max(1, min(int(k), n_gallery)) for k in ks}))
    topk = int(min(max(topk, max(ks)), n_gallery))

    nearest_per_class = np.empty((n_test, len(classes)), dtype=np.float64)
    topk_index = np.empty((n_test, topk), dtype=np.int64)
    topk_distance = np.empty((n_test, topk), dtype=np.float64)
    predicted = {k: np.empty(n_test, dtype=classes.dtype) for k in ks}

    query_rows = np.flatnonzero(test_labels != BENIGN)
    query_ap = np.zeros(len(query_rows), dtype=np.float64)
    query_p_at = {k: np.zeros(len(query_rows), dtype=np.float64) for k in ks}
    query_position = {int(r): i for i, r in enumerate(query_rows.tolist())}
    code_of = {str(c): i for i, c in enumerate(classes.tolist())}

    for start in range(0, n_test, chunk):
        stop = min(start + chunk, n_test)
        distances = pairwise_distances(test_embeddings[start:stop], gallery)
        rows = np.arange(stop - start)[:, None]

        nearest_per_class[start:stop] = np.minimum.reduceat(distances, starts, axis=1)

        # `argpartition` leaves the k candidates in arbitrary order, so sort the
        # candidate *indices* before ranking them: a stable sort on distance
        # then breaks ties by gallery index rather than by whatever order the
        # partition happened to leave behind.
        candidates = np.sort(np.argpartition(distances, topk - 1, axis=1)[:, :topk], axis=1)
        candidate_distances = np.take_along_axis(distances, candidates, axis=1)
        inner = np.argsort(candidate_distances, axis=1, kind="stable")
        ranked = candidates[rows, inner]
        # Back to original gallery order: `gallery.npz` is written unsorted, and
        # an index into the sorted copy would point at a different graph.
        topk_index[start:stop] = order[ranked]
        topk_distance[start:stop] = candidate_distances[rows, inner]

        neighbour_codes = sorted_codes[ranked]
        for k in ks:
            predicted[k][start:stop] = _vote(
                neighbour_codes[:, :k], topk_distance[start:stop, :k], classes)

        # Retrieval needs a full ranking, which is the gallery's whole width, so
        # only the attack queries get one and only a few at a time.
        in_chunk = query_rows[(query_rows >= start) & (query_rows < stop)]
        for begin in range(0, len(in_chunk), GALLERY_QUERY_BLOCK):
            block = in_chunk[begin:begin + GALLERY_QUERY_BLOCK]
            ranking = np.argsort(distances[block - start], axis=1, kind="stable")
            neighbours = sorted_codes[ranking]
            del ranking
            for j, row in enumerate(block.tolist()):
                code = code_of.get(str(test_labels[row]))
                if code is None or counts[code] == 0:
                    # Nothing of this class in the gallery: undefined, not zero.
                    continue
                hits = neighbours[j] == code
                at = query_position[row]
                query_ap[at] = _average_precision(hits)
                for k in ks:
                    query_p_at[k][at] = float(hits[:k].mean())
            del neighbours
        del distances

    return GalleryScan(
        gallery_classes=[str(c) for c in classes.tolist()],
        gallery_counts=counts,
        n_reference=int(n_gallery),
        n_reference_attacks=int((train_labels != BENIGN).sum()),
        nearest_per_class=nearest_per_class,
        topk_index=topk_index,
        topk_distance=topk_distance,
        predicted=predicted,
        query_rows=query_rows,
        query_ap=query_ap,
        query_p_at=query_p_at,
    )


def gallery_retrieval_metrics(
    test_labels: np.ndarray,
    *,
    scan: GalleryScan,
    ks: tuple[int, ...] = (1, 5),
    macro_exclude: frozenset[str] = frozenset(),
) -> dict:
    """Retrieval with the training corpus as the gallery.

    Same schema as `retrieval_metrics`, and deliberately so -- the report and
    the dashboard render both with one set of code. One semantic difference,
    and it matters: `n_relevant` is how many graphs of that class are in the
    *gallery*, with no `- 1`, because the query set and the gallery are
    disjoint and nothing self-excludes. The two mAPs are therefore not
    comparable numbers; they are answers to different questions over
    differently-sized galleries.
    """
    test_labels = np.asarray(test_labels)
    gallery_count = dict(zip(scan.gallery_classes, scan.gallery_counts.tolist()))
    position = {int(r): i for i, r in enumerate(scan.query_rows.tolist())}
    ks = tuple(k for k in ks if k in scan.query_p_at)

    per_class: dict[str, dict] = {}
    for label in sorted({str(c) for c in test_labels.tolist()}):
        if label == BENIGN:
            continue
        rows = np.flatnonzero(test_labels == label)
        n_gallery = int(gallery_count.get(label, 0))
        entry = {"n_queries": int(len(rows)), "n_gallery": n_gallery,
                 "n_relevant": n_gallery, "in_gallery": bool(n_gallery)}
        if n_gallery:
            at = [position[int(r)] for r in rows.tolist()]
            for k in ks:
                entry[f"p_at_{k}"] = float(scan.query_p_at[k][at].mean())
            entry["map"] = float(scan.query_ap[at].mean())
        per_class[label] = entry

    scored = {k: v for k, v in per_class.items()
              if v["n_relevant"] >= 1 and k not in macro_exclude}
    macro: dict = {}
    if scored:
        for key in [f"p_at_{k}" for k in ks] + ["map"]:
            macro[f"macro_{key}"] = float(np.mean([v[key] for v in scored.values()]))
    macro["n_classes_scored"] = len(scored)
    macro["classes_scored"] = sorted(scored)
    return {"per_class": per_class, **macro}


def gallery_knn_metrics(
    test_labels: np.ndarray,
    *,
    scan: GalleryScan,
    ks: tuple[int, ...] = (1, 5),
    macro_exclude: frozenset[str] = frozenset(),
) -> dict:
    """Label a test graph by a k-nearest vote over the training corpus.

    This is the inference-time classifier, so it is scored as one: precision
    and recall per class, not only an average. Per-class *precision* is the
    column that answers the question the model exists for -- an incoming graph
    whose nearest known neighbour is a reverse shell, how often is it one?

    `attack_macro_f1` rather than `macro_f1` is the headline: benign is ~94% of
    the held-out split and its F1 is high for free.
    """
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    test_labels = np.asarray(test_labels)
    classes = sorted(set(map(str, test_labels.tolist())) | set(scan.gallery_classes))
    index_of = {c: i for i, c in enumerate(classes)}
    attacks = [c for c in classes if c != BENIGN and c not in macro_exclude]

    variants: dict[str, dict] = {}
    for k in ks:
        if k not in scan.predicted:
            continue
        predicted = scan.predicted[k]
        precision, recall, f1, support = precision_recall_fscore_support(
            test_labels, predicted, labels=classes, zero_division=0)
        variants[f"knn{k}"] = {
            "accuracy": float((predicted == test_labels).mean()),
            "macro_f1": float(f1_score(test_labels, predicted, labels=classes,
                                       average="macro", zero_division=0)),
            "attack_macro_f1": float(np.mean([f1[index_of[c]] for c in attacks]))
                               if attacks else float("nan"),
            "classes": classes,
            "confusion": confusion_matrix(test_labels, predicted,
                                          labels=classes).tolist(),
            "per_class": {
                c: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i]),
                    "predicted": int((predicted == c).sum())}
                for i, c in enumerate(classes)},
        }

    if not variants:
        return {}
    # Each space headlines its own best k, and every space reports both -- the
    # same bargain `detection_metrics` makes. Nothing is hidden by it, but the
    # headline column can be comparing a 1-NN against a 5-NN, so read the
    # variants table when two spaces are close.
    best = max(variants.values(),
               key=lambda v: v["attack_macro_f1"]
               if v["attack_macro_f1"] == v["attack_macro_f1"] else -np.inf)
    out = {"best_k": next(k for k, v in variants.items() if v is best),
           "variants": variants}
    out.update(best)
    return out


def gallery_knn_ignore_benign_metrics(
    test_labels: np.ndarray,
    *,
    test_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    ks: tuple[int, ...] = (1, 3),
    macro_exclude: frozenset[str] = frozenset(),
) -> dict:
    """The same k-NN vote, but benign training graphs are never candidates.

    Benign is ~94% of the corpus, so an ordinary vote is dominated by it at any
    k worth reporting. Dropping it from the gallery asks a narrower question:
    among the attacks the model knows, which is this graph closest to? Every
    held-out graph -- benign ones included -- is forced into an attack class,
    there is no abstaining, so this is a "which attack" view, not a detector.
    """
    train_embeddings = np.asarray(train_embeddings)
    train_labels = np.asarray(train_labels)
    attack_rows = train_labels != BENIGN
    if not attack_rows.any():
        return {}
    scan = gallery_scan(test_embeddings, test_labels,
                        train_embeddings[attack_rows], train_labels[attack_rows], ks=ks)
    return gallery_knn_metrics(test_labels, scan=scan, ks=ks, macro_exclude=macro_exclude)


def core_attack_neighbors(
    test_labels: np.ndarray,
    test_scenarios: np.ndarray,
    test_graph_ids: np.ndarray,
    *,
    test_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    train_scenarios: np.ndarray,
    train_graph_ids: np.ndarray,
    core_classes: frozenset[str] = CORE_ATTACK_CLASSES,
) -> list[dict]:
    """For each held-out core-attack graph, the single closest attack in the corpus.

    Not a metric, a listing: one row per held-out graph in `core_classes`, naming
    which training attack graph its embedding landed nearest to, benign entirely
    excluded from the gallery (same reasoning as `gallery_knn_ignore_benign_metrics`
    -- this asks "which known attack is this most like", not "is this attack-shaped
    at all"). The macro AP in `gallery_detection_metrics` says how well-separated
    these classes are in aggregate; this says, graph by graph, what a lookup would
    actually hand an analyst.
    """
    test_labels = np.asarray(test_labels)
    train_labels = np.asarray(train_labels)
    attack_rows = train_labels != BENIGN
    if not attack_rows.any():
        return []
    attack_index = np.flatnonzero(attack_rows)
    scan = gallery_scan(test_embeddings, test_labels,
                        train_embeddings[attack_rows], train_labels[attack_rows], ks=(1,))

    rows = []
    for row, label in enumerate(test_labels.tolist()):
        if label not in core_classes:
            continue
        nearest = int(attack_index[int(scan.topk_index[row, 0])])
        nearest_label = str(train_labels[nearest])
        rows.append({
            "query_label": str(label),
            "query_scenario": str(test_scenarios[row]),
            "query_graph_id": int(test_graph_ids[row]),
            "nearest_label": nearest_label,
            "nearest_scenario": str(train_scenarios[nearest]),
            "nearest_graph_id": int(train_graph_ids[nearest]),
            "distance": float(scan.topk_distance[row, 0]),
            "correct": nearest_label == label,
        })
    rows.sort(key=lambda e: (e["query_label"], e["query_scenario"], e["query_graph_id"]))
    return rows


def gallery_detection_metrics(
    test_labels: np.ndarray,
    *,
    scan: GalleryScan,
    min_support: int = GALLERY_MIN_SUPPORT,
    macro_exclude: frozenset[str] = frozenset(),
    class_subset: frozenset[str] | None = CORE_ATTACK_CLASSES,
    subset_min_support: int = 1,
) -> dict:
    """One detector per known attack class: distance to the nearest known C.

    The most literal reading of the brief. It is not the same question as
    retrieval `p_at_1`, which only ever queries the class's own members; here
    every held-out graph is a query, benign included, so this is what an
    operator actually runs -- threshold the distance to the known reverse
    shells and see what comes back.

    Most classes cannot support it. A class with one held-out graph has an
    average precision that is the rank of that graph, so anything under
    `min_support` positives is computed, marked `scored: false`, and kept out
    of the macro.

    `class_subset` adds a second macro average over just those classes
    (`macro_average_precision_subset`), scored at `subset_min_support` instead
    of `min_support` -- see `CORE_ATTACK_CLASSES`. It does not touch the
    all-class `macro_average_precision` above; both are always reported.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    test_labels = np.asarray(test_labels)
    per_class: dict[str, dict] = {}
    for i, label in enumerate(scan.gallery_classes):
        if label == BENIGN:
            continue
        truth = (test_labels == label).astype(int)
        n_positive = int(truth.sum())
        base_rate = float(truth.mean()) if len(truth) else float("nan")
        in_subset = bool(class_subset and label in class_subset)
        entry = {
            "n_positive": n_positive,
            "n_gallery": int(scan.gallery_counts[i]),
            "base_rate": base_rate,
            "scored": bool(n_positive >= min_support and label not in macro_exclude),
            "in_subset": in_subset,
            "scored_subset": bool(in_subset and n_positive >= subset_min_support
                                  and label not in macro_exclude),
            "average_precision": float("nan"),
            "roc_auc": float("nan"),
            "lift_over_base_rate": float("nan"),
        }
        if n_positive and truth.min() != truth.max():
            scores = -scan.nearest_per_class[:, i]
            average_precision = float(average_precision_score(truth, scores))
            entry["average_precision"] = average_precision
            entry["roc_auc"] = float(roc_auc_score(truth, scores))
            if base_rate > 0:
                entry["lift_over_base_rate"] = float(average_precision / base_rate)
        else:
            entry["scored"] = False
            entry["scored_subset"] = False
        per_class[label] = entry

    present = set(scan.gallery_classes) | set(test_labels.tolist())
    scored = {k: v for k, v in per_class.items() if v["scored"]}
    scored_subset = {k: v for k, v in per_class.items() if v["scored_subset"]}
    out = {
        "min_support": int(min_support),
        "per_class": per_class,
        "n_classes_scored": len(scored),
        "classes_scored": sorted(scored),
        "macro_average_precision": float("nan"),
        "macro_lift_over_base_rate": float("nan"),
        # The core classes this run has at all; one dropped before the split
        # (`--exclude-class`) is not part of what was measured.
        "subset_classes": sorted(c for c in class_subset
                                 if c in present) if class_subset else [],
        "subset_min_support": int(subset_min_support),
        "n_classes_scored_subset": len(scored_subset),
        "classes_scored_subset": sorted(scored_subset),
        "macro_average_precision_subset": float("nan"),
        "macro_lift_over_base_rate_subset": float("nan"),
    }
    if scored:
        out["macro_average_precision"] = float(
            np.mean([v["average_precision"] for v in scored.values()]))
        out["macro_lift_over_base_rate"] = float(
            np.mean([v["lift_over_base_rate"] for v in scored.values()]))
    if scored_subset:
        out["macro_average_precision_subset"] = float(
            np.mean([v["average_precision"] for v in scored_subset.values()]))
        out["macro_lift_over_base_rate_subset"] = float(
            np.mean([v["lift_over_base_rate"] for v in scored_subset.values()]))
    return out


def gallery_metrics(
    test_embeddings: np.ndarray | None,
    test_labels: np.ndarray,
    train_embeddings: np.ndarray | None,
    train_labels: np.ndarray | None,
    *,
    ks: tuple[int, ...] = (1, 5),
    macro_exclude: frozenset[str] = frozenset(),
    split_kind: str = "by_graph",
    min_support: int = GALLERY_MIN_SUPPORT,
    scan: GalleryScan | None = None,
) -> tuple[dict, GalleryScan | None]:
    """The whole training-corpus battery, and the scan it was computed from.

    The scan comes back because the runner exports its per-row arrays: the
    dashboard must show the same neighbours and the same predicted class that
    these numbers were computed from, and recomputing them in the browser from
    float32 storage would disagree at near-ties.

    `split_kind` is carried, not used. Under a random by-graph split the
    training corpus holds graphs from the same scenario files as the queries --
    often the same incident minutes apart, with the same hosts and addresses --
    so the lookup measures near-duplicate retrieval rather than inference. The
    number is still computed; the report says which kind it is.
    """
    test_labels = np.asarray(test_labels)
    if scan is None:
        if train_labels is None or not len(np.asarray(train_labels)) or not len(test_labels):
            return {"available": False, "split_kind": split_kind}, None
        scan = gallery_scan(test_embeddings, test_labels,
                            train_embeddings, train_labels, ks=ks)

    missing = sorted({str(c) for c in test_labels.tolist()}
                     - set(scan.gallery_classes))
    block = {
        "available": True,
        "split_kind": split_kind,
        "n_reference": scan.n_reference,
        "n_reference_attacks": scan.n_reference_attacks,
        "gallery_classes": list(scan.gallery_classes),
        "gallery_attack_classes": [c for c in scan.gallery_classes if c != BENIGN],
        "gallery_class_counts": {c: int(n) for c, n
                                 in zip(scan.gallery_classes,
                                        scan.gallery_counts.tolist())},
        "classes_missing_from_gallery": missing,
        "retrieval": gallery_retrieval_metrics(
            test_labels, scan=scan, ks=ks, macro_exclude=macro_exclude),
        "knn": gallery_knn_metrics(
            test_labels, scan=scan, ks=ks, macro_exclude=macro_exclude),
        "knn_ignore_benign": (
            gallery_knn_ignore_benign_metrics(
                test_labels, test_embeddings=test_embeddings,
                train_embeddings=train_embeddings, train_labels=train_labels,
                macro_exclude=macro_exclude)
            if test_embeddings is not None and train_embeddings is not None
            and train_labels is not None else {}
        ),
        "detection": gallery_detection_metrics(
            test_labels, scan=scan, min_support=min_support,
            macro_exclude=macro_exclude),
    }
    return block, scan


# --------------------------------------------------------------------------
# 4. geometry


def geometry_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    """Mean inter/intra class distances, and silhouette over the attack classes.

    The class-pair sums come out of `M.T @ D @ M` with `M` the one-hot class
    indicator, rather than by slicing a block per class pair. The blocks are the
    obvious way to write it and the reason it is not written that way is size:
    with whole scenarios held out, benign alone is thousands of graphs and the
    benign-vs-benign block is a multi-gigabyte copy of a matrix already in
    memory. The matmul allocates `n x classes` instead.
    """
    from sklearn.metrics import silhouette_score

    classes = sorted(set(labels.tolist()))
    distances = pairwise_distances(embeddings)
    indicator = np.zeros((len(labels), len(classes)), dtype=np.float64)
    index_of = {c: i for i, c in enumerate(classes)}
    indicator[np.arange(len(labels)), [index_of[str(c)] for c in labels.tolist()]] = 1.0

    sums = indicator.T @ distances @ indicator
    sizes = indicator.sum(0)
    counts = np.outer(sizes, sizes)
    # A graph is not its own neighbour: drop the diagonal from both the sum and
    # the count of every within-class block.
    np.fill_diagonal(sums, np.diagonal(sums) - indicator.T @ np.diagonal(distances))
    np.fill_diagonal(counts, sizes * (sizes - 1))

    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    attack = labels != BENIGN
    silhouette = float("nan")
    attack_classes = set(labels[attack].tolist())
    if attack.sum() > len(attack_classes) >= 2:
        silhouette = float(silhouette_score(embeddings[attack], labels[attack]))

    intra = np.nanmean(np.diag(matrix))
    inter = np.nanmean(matrix[~np.eye(len(classes), dtype=bool)])
    return {
        "classes": classes,
        "distance_matrix": matrix.tolist(),
        "mean_intra_class": float(intra),
        "mean_inter_class": float(inter),
        "separation_ratio": float(inter / intra) if intra > 0 else float("nan"),
        "attack_silhouette": silhouette,
    }


# --------------------------------------------------------------------------
# per held-out scenario


def per_scenario_metrics(
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    test_scenarios: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    *,
    macro_exclude: frozenset[str] = frozenset(),
    gallery_scan_: "GalleryScan | None" = None,
    split_kind: str = "by_graph",
) -> dict:
    """Retrieval and detection recomputed inside each held-out scenario alone.

    Pooling the held-out scenarios and scoring them together flatters the
    result in a specific way: a query can be answered by another graph from its
    own file, which shares the file's hosts and IPs. Restricting both the query
    and the gallery to one scenario at a time removes that, and the spread
    across scenarios is itself the finding -- it says how much the numbers
    depend on which estate you happen to be looking at.

    The `gallery` entry is deliberately not symmetric with the rest. Its
    queries narrow to the one file, but its gallery stays the whole training
    corpus, because that is what inference looks like: you do not get to
    restrict what you already know to the estate the alert came from.
    """
    out: dict[str, dict] = {}
    for scenario in sorted({str(s) for s in test_scenarios.tolist()}):
        rows = test_scenarios == scenario
        labels = test_labels[rows]
        embeddings = test_embeddings[rows]
        entry: dict = {
            "n_graphs": int(rows.sum()),
            "n_attacks": int((labels != BENIGN).sum()),
            "classes": sorted({str(c) for c in labels[labels != BENIGN].tolist()}),
        }
        if len(labels) >= 2:
            entry["retrieval"] = retrieval_metrics(embeddings, labels,
                                                   macro_exclude=macro_exclude)
            entry["detection"] = detection_metrics(embeddings, labels,
                                                   train_embeddings, train_labels)
            entry["knn"] = knn_metrics(embeddings, labels)
            if gallery_scan_ is not None:
                entry["gallery"], _ = gallery_metrics(
                    None, labels, None, None, scan=gallery_scan_.take(np.flatnonzero(rows)),
                    macro_exclude=macro_exclude, split_kind=split_kind)
        out[scenario] = entry
    return out


# --------------------------------------------------------------------------
# unseen classes


def unseen_class_report(
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    unseen: tuple[str, ...],
) -> dict:
    """Where do classes the model never trained on land?

    Not a headline metric -- these classes have 1-2 graphs -- but it is free,
    and it says whether an unfamiliar attack lands near the attacks or out with
    the benign traffic.
    """
    reference = train_embeddings[train_labels != BENIGN]
    reference_labels = train_labels[train_labels != BENIGN]
    benign = train_embeddings[train_labels == BENIGN]
    if len(reference) == 0 or len(benign) == 0:
        return {}

    out = {}
    for label in unseen:
        rows = np.flatnonzero(test_labels == label)
        if not len(rows):
            continue
        to_attack = pairwise_distances(test_embeddings[rows], reference)
        to_benign = pairwise_distances(test_embeddings[rows], benign).min(axis=1)
        nearest = reference_labels[to_attack.argmin(axis=1)]
        out[label] = {
            "n": int(len(rows)),
            "mean_dist_nearest_attack": float(to_attack.min(axis=1).mean()),
            "mean_dist_nearest_benign": float(to_benign.mean()),
            "nearest_attack_class": nearest.tolist(),
            "closer_to_attack": bool((to_attack.min(axis=1) < to_benign).mean() > 0.5),
        }
    return out


# --------------------------------------------------------------------------
# the whole battery


@dataclass(slots=True)
class SpaceReport:
    """Every metric for one embedding space (a model, or a baseline)."""

    name: str
    pairs: dict = field(default_factory=dict)
    retrieval: dict = field(default_factory=dict)
    knn: dict = field(default_factory=dict)
    detection: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    unseen: dict = field(default_factory=dict)
    per_scenario: dict = field(default_factory=dict)
    gallery: dict = field(default_factory=dict)
    # One row per held-out core-attack graph, naming its nearest corpus attack.
    # Populated by the runner, not `evaluate_space` -- it needs scenario/graph_id
    # identity that only the runner has alongside the embeddings.
    core_neighbors: list = field(default_factory=list)
    # The raw per-query arrays behind `gallery`, kept so the runner can export
    # them. `to_dict` enumerates its fields, so this never reaches the JSON.
    scan: "GalleryScan | None" = None

    def to_dict(self) -> dict:
        return {
            "name": self.name, "pairs": self.pairs, "retrieval": self.retrieval,
            "knn": self.knn, "detection": self.detection,
            "geometry": self.geometry, "unseen": self.unseen,
            "per_scenario": self.per_scenario, "gallery": self.gallery,
            "core_neighbors": self.core_neighbors,
        }

    def headline(self) -> dict:
        """The numbers worth putting side by side across spaces.

        The `gallery_*` four are the operational ones; the rest describe the
        held-out split's own geometry and are kept because they say *why* a
        gallery number came out the way it did.
        """
        nan = float("nan")
        retrieval = self.gallery.get("retrieval", {})
        return {
            "pair_auc": self.pairs.get("auc_all", nan),
            "macro_map": self.retrieval.get("macro_map", nan),
            "macro_p_at_1": self.retrieval.get("macro_p_at_1", nan),
            "detection_ap": self.detection.get("average_precision", nan),
            "gallery_macro_map": retrieval.get("macro_map", nan),
            "gallery_macro_p_at_1": retrieval.get("macro_p_at_1", nan),
            "gallery_attack_f1": self.gallery.get("knn", {}).get("attack_macro_f1", nan),
            "gallery_detection_ap": self.gallery.get("detection", {}).get(
                "macro_average_precision", nan),
            "gallery_detection_ap_core": self.gallery.get("detection", {}).get(
                "macro_average_precision_subset", nan),
        }


def evaluate_space(
    name: str,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    *,
    pair_scores: np.ndarray | None = None,
    test_pairs: PairBatch | None = None,
    unseen: tuple[str, ...] = (),
    macro_exclude: tuple[str, ...] | None = None,
    test_scenarios: np.ndarray | None = None,
    margin: float = 1.0,
    split_kind: str = "by_graph",
) -> SpaceReport:
    """Run the full battery over one embedding space."""
    report = SpaceReport(name=name)
    if pair_scores is not None and test_pairs is not None:
        report.pairs = pair_metrics(pair_scores, test_pairs, margin=margin)
    # Classes kept out of the macro average are the anecdotes -- one or two
    # graphs, enough to drag a macro mean around for reasons that have nothing
    # to do with the model. A class the model never trained on but that still
    # has hundreds of held-out graphs is not an anecdote and stays in.
    excluded = frozenset(unseen if macro_exclude is None else macro_exclude)
    report.retrieval = retrieval_metrics(test_embeddings, test_labels,
                                         macro_exclude=excluded)
    report.knn = knn_metrics(test_embeddings, test_labels)
    report.detection = detection_metrics(test_embeddings, test_labels,
                                         train_embeddings, train_labels)
    report.geometry = geometry_metrics(test_embeddings, test_labels)
    report.unseen = unseen_class_report(test_embeddings, test_labels,
                                        train_embeddings, train_labels, unseen)
    report.gallery, report.scan = gallery_metrics(
        test_embeddings, test_labels, train_embeddings, train_labels,
        macro_exclude=excluded, split_kind=split_kind)
    if test_scenarios is not None and len({str(s) for s in test_scenarios.tolist()}) > 1:
        report.per_scenario = per_scenario_metrics(
            test_embeddings, test_labels, test_scenarios,
            train_embeddings, train_labels, macro_exclude=excluded,
            gallery_scan_=report.scan, split_kind=split_kind)
    return report


def pair_scores_from_embeddings(embeddings: np.ndarray, batch: PairBatch,
                                index: dict[int, int]) -> np.ndarray:
    """Pair similarity from a precomputed embedding table.

    `index` maps a dataset graph index to its row, so a baseline that cannot be
    run as a model (mean pooling) goes through exactly the same pair metric.
    """
    left = embeddings[[index[i] for i in batch.left]]
    right = embeddings[[index[i] for i in batch.right]]
    return -((left - right) ** 2).sum(1)
