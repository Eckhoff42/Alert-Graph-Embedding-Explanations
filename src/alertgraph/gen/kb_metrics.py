"""What a cleaned knowledge base looks like, against the original one.

Every function here reads a state -- the training attack embeddings plus which
nodes were deleted from which graph -- and says how tight and how separated the
classes are, using the same kNN neighbourhoods the explanation searches use
(`neighbourhood.py`). The state can be the original KB, the greedy result, or
one seed of a random baseline. `aggregate` folds many seeds into mean +/- std.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..builder import graph_label
from . import evaluate
from .config import BENIGN
from .neighbourhood import DEFAULT_K, DEFAULT_Q, DEFAULT_TOL, Neighbourhoods


def _f(value) -> float | None:
    """A JSON-safe float: None for nan and inf."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def silhouettes(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-point silhouette, sklearn's definition (0 for singleton classes)."""
    from sklearn.metrics import silhouette_samples

    if len(np.unique(y)) < 2:
        return np.zeros(len(Z))
    return silhouette_samples(Z, y, metric="euclidean")


def kb_metrics(Z: np.ndarray, y: np.ndarray, classes: list[str], n_nodes: np.ndarray, *,
               ref_tau: dict[str, float] | None = None, k: int = DEFAULT_K,
               q: float = DEFAULT_Q, tol: float = DEFAULT_TOL) -> dict:
    """Silhouette, neighbourhoods, separation and the size confound of one KB state.

    `ref_tau` are the original radii: "inside the original tau" is what shows a
    class tightening, since a refitted radius puts about q of the members
    inside by construction.
    """
    from scipy import stats

    Z = np.asarray(Z, np.float64)
    names = np.asarray(classes)[y]
    sil = silhouettes(Z, y)
    hoods = Neighbourhoods.fit(Z, names, k=k, q=q, tol=tol, skip=())
    # The same distances `Neighbourhoods` scores with, so tau and the member
    # scores below agree with it exactly.
    D = np.sqrt(evaluate.pairwise_distances(Z))

    per_class: dict[str, dict] = {}
    own_ratio = np.full(len(Z), np.nan)
    own_score = np.full(len(Z), np.nan)
    attack = np.ones(len(Z), bool)
    for c, name in enumerate(classes):
        rows = np.flatnonzero(y == c)
        entry: dict = {"n": int(len(rows)), "silhouette": _f(sil[rows].mean()) if len(rows) else None}
        region = hoods.regions.get(name)
        if region is not None:
            within = D[np.ix_(rows, rows)].copy()
            np.fill_diagonal(within, np.inf)
            loo = np.sort(within, axis=1)[:, region.k - 1]
            ratio = loo / region.tau if region.tau > 0 else np.where(loo > 0, np.inf, 0.0)
            own_ratio[rows], own_score[rows] = ratio, loo
            others = np.flatnonzero(attack & (y != c))
            score = (np.partition(D[np.ix_(others, rows)], region.k - 1, axis=1)[:, region.k - 1]
                     if len(others) else np.zeros(0))
            by_class = Counter(names[others[score <= region.tau]].tolist())
            entry.update({
                "k": region.k,
                "tau": _f(region.tau),
                "mean_loo": _f(loo.mean()),
                "inside": int((ratio <= 1.0).sum()),
                "fringe_band": int(((ratio > 1.0) & (ratio <= 1.0 + tol)).sum()),
                "within_fringe": int((ratio <= 1.0 + tol).sum()),
                "inside_pct": _f((ratio <= 1.0).mean()),
                "within_fringe_pct": _f((ratio <= 1.0 + tol).mean()),
                "intrusion_inside": int((score <= region.tau).sum()),
                "intrusion_fringe": int((score <= (1.0 + tol) * region.tau).sum()),
                "intrusion_by_class": dict(sorted(by_class.items())),
            })
            if ref_tau and ref_tau.get(name) is not None:
                entry["inside_ref_tau"] = int((loo <= ref_tau[name]).sum())
                entry["inside_ref_tau_pct"] = _f((loo <= ref_tau[name]).mean())
        per_class[name] = entry

    # Separation: centroid distances, raw and over the two classes' mean
    # within-class distance (> 1: the centres are further apart than a typical
    # pair inside either class).
    C = len(classes)
    centroids = np.stack([Z[y == c].mean(0) for c in range(C)])
    centroid = np.sqrt(evaluate.pairwise_distances(centroids))
    intra = np.full(C, np.nan)
    for c in range(C):
        rows = np.flatnonzero(y == c)
        if len(rows) >= 2:
            block = D[np.ix_(rows, rows)]
            intra[c] = block.sum() / (len(rows) * (len(rows) - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        normalised = centroid / ((intra[:, None] + intra[None, :]) / 2)
    np.fill_diagonal(normalised, np.nan)
    for c, name in enumerate(classes):
        per_class[name]["mean_intra"] = _f(intra[c])

    norms = np.linalg.norm(Z, axis=1)
    n_nodes = np.asarray(n_nodes, np.float64)
    pearson = stats.pearsonr(norms, n_nodes) if np.ptp(n_nodes) > 0 else None
    spearman = stats.spearmanr(norms, n_nodes) if np.ptp(n_nodes) > 0 else None

    def zone_of(r: float) -> str:
        if np.isnan(r):
            return "none"  # a class with no region (one member)
        return "inside" if r <= 1.0 else "fringe" if r <= 1.0 + tol else "outside"

    # Mean over classes of two or more members of the class mean: what the
    # `balanced` objective maximises.
    class_means = [sil[y == c].mean() for c in range(len(classes)) if (y == c).sum() > 1]
    from .dbcv import dbcv_reference

    dbcv, validity = dbcv_reference(Z, np.asarray(y), n_classes=len(classes))
    for c, name in enumerate(classes):
        per_class[name]["dbcv_validity"] = _f(validity[c]) if (y == c).sum() > 1 else None
    return {
        "silhouette": _f(sil.mean()),
        "silhouette_balanced": _f(np.mean(class_means)) if class_means else None,
        "dbcv": _f(dbcv),
        "classes": per_class,
        "separation": {
            "centroid": [[_f(v) for v in row] for row in centroid],
            "normalised": [[_f(v) for v in row] for row in normalised],
        },
        "size": {
            "pearson": _f(pearson.statistic) if pearson is not None else None,
            "pearson_p": _f(pearson.pvalue) if pearson is not None else None,
            "spearman": _f(spearman.statistic) if spearman is not None else None,
            "spearman_p": _f(spearman.pvalue) if spearman is not None else None,
            "mean_norm": _f(norms.mean()),
            "mean_nodes": _f(n_nodes.mean()),
        },
        # Per graph, not aggregated: graphs.csv and the UI read these.
        "_graphs": {
            "silhouette": sil,
            "own_ratio": own_ratio,
            "own_score": own_score,
            "zone": [zone_of(r) for r in own_ratio],
        },
    }


def light_metrics(Z: np.ndarray, y: np.ndarray, classes: list[str], ref_tau: dict[str, float],
                  *, k: int = DEFAULT_K, q: float = DEFAULT_Q) -> dict:
    """Per-class tau and inside-the-original-tau along a trajectory, cheaply."""
    Z = np.asarray(Z, np.float64)
    D = np.sqrt(evaluate.pairwise_distances(Z))
    out = {}
    for c, name in enumerate(classes):
        rows = np.flatnonzero(y == c)
        if len(rows) < 2:
            continue
        k_c = min(k, len(rows) - 1)
        within = D[np.ix_(rows, rows)].copy()
        np.fill_diagonal(within, np.inf)
        loo = np.sort(within, axis=1)[:, k_c - 1]
        out[name] = {"tau": _f(np.quantile(loo, q)),
                     "inside_ref_tau_pct": _f((loo <= ref_tau[name]).mean())
                     if ref_tau.get(name) is not None else None}
    return out


def strip_private(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


# --------------------------------------------------------------------------
# what was removed


def node_category(counts: Counter, own: str) -> str:
    """A node by its alerts' labels: all benign, mostly its own class, or mostly another."""
    label = graph_label(counts)
    return "benign" if label == BENIGN else "own" if label == own else "other"


def removal_stats(graphs, deleted: list[list[int]]) -> dict:
    """How much went, in nodes and in alerts, and what the labels say it was."""
    nodes = alerts = touched = hit = 0
    total_nodes = total_alerts = 0
    by_nodes = Counter()
    by_alerts = Counter()
    fractions = []
    for kg, gone in zip(graphs, deleted):
        total_nodes += kg.n0
        total_alerts += int(kg.alerts.sum())
        fractions.append(len(gone) / kg.n0)
        if not gone:
            continue
        touched += 1
        hit += int(len(gone) >= kg.budget)
        nodes += len(gone)
        for node in gone:
            counts = kg.labels[node]
            alerts += int(kg.alerts[node])
            by_nodes[node_category(counts, kg.label)] += 1
            benign = counts.get(BENIGN, 0)
            own = counts.get(kg.label, 0)
            by_alerts["benign"] += benign
            by_alerts["own"] += own
            by_alerts["other"] += sum(counts.values()) - benign - own

    def shares(counter: Counter) -> dict:
        total = sum(counter.values())
        return {key: _f(counter[key] / total) if total else None
                for key in ("benign", "own", "other")}

    return {
        "nodes": nodes,
        "alerts": alerts,
        "nodes_pct": _f(nodes / total_nodes) if total_nodes else None,
        "alerts_pct": _f(alerts / total_alerts) if total_alerts else None,
        "graphs_touched": touched,
        "graphs_hit_budget": hit,
        "mean_frac_removed": _f(np.mean(fractions)) if fractions else None,
        "label_nodes": {k: int(by_nodes[k]) for k in ("benign", "own", "other")},
        "label_alerts": {k: int(by_alerts[k]) for k in ("benign", "own", "other")},
        "label_nodes_share": shares(by_nodes),
        "label_alerts_share": shares(by_alerts),
    }


def rule_rows(graphs, greedy: list[list[int]], matched: list[list[list[int]]],
              global_: list[list[list[int]]]) -> tuple[list[dict], dict]:
    """Removal frequency by (class, rule, IDS source), greedy against random.

    Returns the rows and the rules (by rule name and IDS source) removed by the
    greedy search in two or more classes, and in exactly one.
    """
    table: dict[tuple, dict] = {}

    def row(kg, node) -> dict:
        meta = kg.subject.nodes[node]
        key = (kg.label, meta["name"], ids_source(meta))
        if key not in table:
            table[key] = {"class": key[0], "rule": key[1], "ids_source": key[2],
                          "nodes": 0, "alerts": 0, "removed": 0, "removed_alerts": 0,
                          "removed_matched_mean": 0.0, "removed_global_mean": 0.0}
        return table[key]

    for kg in graphs:
        for node in range(kg.n0):
            entry = row(kg, node)
            entry["nodes"] += 1
            entry["alerts"] += int(kg.alerts[node])
    for kg, gone in zip(graphs, greedy):
        for node in gone:
            entry = row(kg, node)
            entry["removed"] += 1
            entry["removed_alerts"] += int(kg.alerts[node])
    for field, seeds in (("removed_matched_mean", matched), ("removed_global_mean", global_)):
        for deleted in seeds:
            for kg, gone in zip(graphs, deleted):
                for node in gone:
                    row(kg, node)[field] += 1.0 / len(seeds)

    classes_per_rule: dict[tuple, set] = {}
    for (cls, rule, source), entry in table.items():
        if entry["removed"]:
            classes_per_rule.setdefault((rule, source), set()).add(cls)
    rows = []
    for entry in table.values():
        entry["kept"] = entry["nodes"] - entry["removed"]
        entry["removed_pct"] = _f(entry["removed"] / entry["nodes"])
        entry["n_classes_removed"] = len(classes_per_rule.get((entry["rule"], entry["ids_source"]), ()))
        entry["removed_matched_mean"] = round(entry["removed_matched_mean"], 4)
        entry["removed_global_mean"] = round(entry["removed_global_mean"], 4)
        rows.append(entry)
    rows.sort(key=lambda r: (-r["removed"], r["class"], r["rule"]))

    def listing(predicate) -> list[dict]:
        out = [{"rule": rule, "ids_source": source, "classes": sorted(classes),
                "removed": sum(table[(c, rule, source)]["removed"] for c in classes)}
               for (rule, source), classes in classes_per_rule.items() if predicate(classes)]
        return sorted(out, key=lambda r: (-len(r["classes"]), -r["removed"], r["rule"]))

    return rows, {"multi_class": listing(lambda s: len(s) >= 2),
                  "single_class": listing(lambda s: len(s) == 1)}


def ids_source(meta: dict) -> str:
    """Wazuh, Suricata or AMiner. Suricata alerts arrive through Wazuh, so the
    node's `source` says wazuh and its `ids_type` says suricata."""
    if meta.get("ids_type") == "suricata":
        return "suricata"
    return meta.get("source") or "unknown"


# --------------------------------------------------------------------------
# many seeds into one


def aggregate(items: list):
    """Mean and std over seeds, leaf by leaf. Lists (matrices) go elementwise."""
    items = [i for i in items if i is not None]
    if not items:
        return None
    first = items[0]
    if isinstance(first, dict):
        keys = [k for k in first if not str(k).startswith("_")]
        return {k: aggregate([i.get(k) for i in items]) for k in keys}
    if isinstance(first, list):
        try:
            arr = np.asarray([[np.nan if v is None else v for v in _flat(i)] for i in items],
                             np.float64)
        except (TypeError, ValueError):
            return None
        shape = np.asarray(first, dtype=object).shape
        with np.errstate(invalid="ignore"), _quiet():
            mean, std = np.nanmean(arr, 0), np.nanstd(arr, 0)
        return {"mean": _nest([_f(v) for v in mean], shape),
                "std": _nest([_f(v) for v in std], shape)}
    if isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool):
        arr = np.asarray(items, np.float64)
        return {"mean": _f(arr.mean()), "std": _f(arr.std())}
    return None


def _flat(value):
    if isinstance(value, list):
        for v in value:
            yield from _flat(v)
    else:
        yield value


def _nest(flat: list, shape: tuple):
    if len(shape) <= 1:
        return flat
    step = int(np.prod(shape[1:]))
    return [_nest(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
