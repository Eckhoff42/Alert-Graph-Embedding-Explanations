"""Where a class's neighbourhood ends, in the full embedding space.

The explainer reports raw distances to every class, but a distance on its own
does not say whether a point is still *among* a class or has wandered off: a
squared distance of 3 is close for one class and far for another. This module
gives each attack class a radius calibrated on its own members, so that any
point -- a held-out graph, or a perturbed one mid-walk -- can be scored as a
ratio to that radius:

    ratio <= 1             inside   (about q of the class's own members are)
    1 < ratio <= 1 + tol   fringe   (the "+50%" band with the default tol)
    ratio > 1 + tol        outside

The score is the plain Euclidean distance to the k-th nearest member of the
class. The radius is the q-quantile of that same score for each member,
measured against the *other* members (leave-one-out). It follows a class of
any shape, several modes included, and makes no assumption about the spread.

The score is a plain distance rather than a squared one, so `tol = 0.5` reads
as "half a radius further out", not the ~22% it would be on a squared scale.

Benign is skipped by default: it is ~18k rows, a pairwise pass over it would
not fit in memory unchunked, and it was never asked to cluster.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import evaluate
from .config import BENIGN

DEFAULT_K = 5
DEFAULT_Q = 0.95
DEFAULT_TOL = 0.5
# Below this many members a radius is a guess, and the client is told so.
RELIABLE_N = 10


def zone(ratio: float, tol: float) -> str:
    if ratio <= 1.0:
        return "inside"
    if ratio <= 1.0 + tol:
        return "fringe"
    return "outside"


@dataclass(slots=True)
class Region:
    """One class: its radius and the scores it came from."""

    name: str
    n: int
    tau: float
    calibration: np.ndarray  # the members' own held-out scores, ascending
    k: int

    @property
    def reliable(self) -> bool:
        return self.n >= RELIABLE_N

    def typicality(self, score: float) -> float:
        """The share of members at least this far out, smoothed (a p-value).

        1 is as central as the most central member; 1/(n+1) is further out
        than every one of them.
        """
        return float(self.typicalities(np.asarray([score]))[0])

    def typicalities(self, scores: np.ndarray) -> np.ndarray:
        """`typicality` for many scores at once."""
        beyond = len(self.calibration) - np.searchsorted(self.calibration, scores, side="left")
        return (beyond + 1) / (len(self.calibration) + 1)

    def to_dict(self) -> dict:
        return {"n": self.n, "tau": self.tau, "reliable": self.reliable, "k": self.k}


class Neighbourhoods:
    """Every attack class's kNN region, fitted on one corpus."""

    def __init__(self, regions: dict[str, Region], q: float, tol: float, *, k: int,
                 embeddings: np.ndarray, members: dict[str, np.ndarray]) -> None:
        self.regions = regions
        self.q = float(q)
        self.tol = float(tol)
        self.k = int(k)
        self.embeddings = embeddings
        self.members = members  # class -> corpus row indices

    @property
    def classes(self) -> list[str]:
        return list(self.regions)

    @classmethod
    def fit(cls, embeddings: np.ndarray, labels: np.ndarray, *, k: int = DEFAULT_K,
            q: float = DEFAULT_Q, tol: float = DEFAULT_TOL,
            skip: tuple[str, ...] = (BENIGN,)) -> "Neighbourhoods":
        embeddings = np.asarray(embeddings, np.float64)
        regions, members = {}, {}
        for name in sorted({str(x) for x in labels.tolist()} - set(skip)):
            rows = np.flatnonzero(labels == name)
            if len(rows) < 2:
                continue  # one member has no other member to be near
            k_c = min(int(k), len(rows) - 1)
            within = evaluate.pairwise_distances(embeddings[rows])
            np.fill_diagonal(within, np.inf)
            calibration = np.sqrt(np.sort(within, axis=1)[:, k_c - 1])
            calibration.sort()
            regions[name] = Region(name, len(rows), float(np.quantile(calibration, q)),
                                   calibration, k=k_c)
            members[name] = rows
        return cls(regions, q, tol, k=k, embeddings=embeddings, members=members)

    def raw(self, queries: np.ndarray, exclude_row: int | None = None) -> np.ndarray:
        """(n_queries, n_classes) scores, in `classes` order."""
        queries = np.asarray(queries, np.float64)
        out = np.empty((len(queries), len(self.regions)))
        for i, (name, region) in enumerate(self.regions.items()):
            rows = self.members[name]
            d = evaluate.pairwise_distances(queries, self.embeddings[rows])
            if exclude_row is not None:
                d[:, rows == exclude_row] = np.inf
            out[:, i] = np.sqrt(np.partition(d, region.k - 1, axis=1)[:, region.k - 1])
        return out

    def ratios(self, queries: np.ndarray, exclude_row: int | None = None) -> np.ndarray:
        scores = self.raw(queries, exclude_row)
        taus = np.asarray([self.regions[c].tau for c in self.classes])
        # A radius of 0 is a class of identical graphs: anything off it is out.
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(taus > 0, scores / np.where(taus > 0, taus, 1.0),
                           np.where(scores > 0, np.inf, 0.0))
        return out

    def assess(self, queries: np.ndarray, label: str,
               exclude_row: int | None = None) -> list[dict]:
        """Per query: where it sits against `label`'s region and every other."""
        scores = self.raw(queries, exclude_row)
        ratios = self.ratios(queries, exclude_row)
        own_at = self.classes.index(label) if label in self.regions else None
        out = []
        for row in range(len(queries)):
            zones = {c: zone(float(ratios[row, i]), self.tol)
                     for i, c in enumerate(self.classes)}
            own = None
            if own_at is not None:
                region = self.regions[label]
                ratio = float(ratios[row, own_at])
                own = {
                    "score": float(scores[row, own_at]),
                    "ratio": _finite(ratio),
                    "p": region.typicality(float(scores[row, own_at])),
                    "zone": zones[label],
                    "reliable": region.reliable,
                }
            out.append({
                "own": own,
                "ratio": {c: _finite(float(ratios[row, i])) for i, c in enumerate(self.classes)},
                "inside": [c for c in self.classes if zones[c] == "inside"],
                "fringe": [c for c in self.classes if zones[c] == "fringe"],
            })
        return out

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "q": self.q,
            "tol": self.tol,
            "classes": {name: region.to_dict() for name, region in self.regions.items()},
        }

    def shapes(self) -> dict:
        """Everything a client needs to draw the regions' limits.

        Regions are drawn around the members themselves, so only the radius
        and the member rows go out; the client already has their coordinates.
        """
        return {
            **self.to_dict(),
            "classes": {name: {**r.to_dict(), "rows": self.members[name].tolist()}
                        for name, r in self.regions.items()},
        }


def _finite(value: float) -> float | None:
    return value if np.isfinite(value) else None


# --------------------------------------------------------------------------
# validation against a held-out split


def validate(hoods: Neighbourhoods, queries: np.ndarray, labels: np.ndarray) -> dict:
    """How well the regions separate a held-out split.

    `coverage` is the share of a class's held-out graphs inside its own region
    (it should land near q if the radius generalises); `intrusion` the share of
    every *other* attack class's graphs, and of benign, that land inside it.
    `overlap[a][b]` is the share of class a's held-out graphs inside region b.
    """
    labels = np.asarray([str(x) for x in labels.tolist()])
    ratios = hoods.ratios(queries)
    inside = ratios <= 1.0
    within_tol = ratios <= 1.0 + hoods.tol
    present = sorted(set(labels.tolist()))
    per_class = {}
    for i, name in enumerate(hoods.classes):
        own = labels == name
        other_attack = (labels != name) & (labels != BENIGN)
        benign = labels == BENIGN
        per_class[name] = {
            **hoods.regions[name].to_dict(),
            "n_test": int(own.sum()),
            "coverage": _share(inside[own, i]),
            "coverage_with_fringe": _share(within_tol[own, i]),
            "intrusion_attack": _share(inside[other_attack, i]),
            "intrusion_benign": _share(inside[benign, i]),
        }
    overlap = {
        a: {b: _share(inside[labels == a, j]) for j, b in enumerate(hoods.classes)}
        for a in present
    }
    lost = ~inside.any(axis=1)
    return {
        **hoods.to_dict(),
        "classes": per_class,
        "overlap": overlap,
        "outside_every_region": {a: _share(lost[labels == a]) for a in present},
    }


TIEBREAKS = ("nearest", "typicality", "ratio")


def membership(hoods: Neighbourhoods, queries: np.ndarray, labels: np.ndarray) -> dict:
    """Which regions each held-out graph falls inside, and one pick among them.

    A graph can sit inside several regions at once, and nothing in the
    calibration says which should win. Two rules, both looking only at the
    regions the graph is already inside (a graph inside none is assigned none):

    `typicality`
        The region where the graph is most typical: the highest conformal
        p-value, the share of that class's own members at least as far out.
        It reads every class on the same scale whatever its spread or size,
        which is what a radius ratio does only at the radius itself. Ties --
        common, since a point more central than every member scores 1 in any
        class -- fall to the ratio.
    `ratio`
        The smallest score / radius: the region the graph is deepest inside.
    `nearest`
        The class of the nearest corpus member, among the regions the graph
        is inside: the corpus lookup, restricted to the classes the regions
        admit. It reads local evidence rather than a class's overall spread,
        so a wide class does not swallow a tight one lying within it.

    Counts, not shares, go out per class, so the client can pool them either
    way. Benign has no region, so for benign "correct" is "inside none"; a
    graph inside none counts as predicted benign.
    """
    labels = np.asarray([str(x) for x in labels.tolist()])
    classes = hoods.classes
    scores = hoods.raw(queries)
    ratios = hoods.ratios(queries)
    p = np.column_stack([hoods.regions[c].typicalities(scores[:, i])
                         for i, c in enumerate(classes)]) if classes else scores
    inside = ratios <= 1.0
    nearest = np.column_stack([
        np.sqrt(evaluate.pairwise_distances(
            queries, hoods.embeddings[hoods.members[c]]).min(axis=1))
        for c in classes]) if classes else scores

    picks = {}
    masked_ratio = np.where(inside, ratios, np.inf)
    masked_nearest = np.where(inside, nearest, np.inf)
    for rule in TIEBREAKS:
        pick = np.full(len(labels), -1)
        for row in np.flatnonzero(inside.any(axis=1)):
            if rule == "ratio":
                pick[row] = int(np.argmin(masked_ratio[row]))
            elif rule == "nearest":
                pick[row] = int(np.argmin(masked_nearest[row]))
            else:
                at = np.flatnonzero(inside[row])
                # lexsort keys run last-first: p descending, then ratio.
                pick[row] = int(at[np.lexsort((ratios[row, at], -p[row, at]))[0]])
        picks[rule] = pick

    per_class = {}
    for name in sorted(set(labels.tolist())):
        own = labels == name
        at = classes.index(name) if name in hoods.regions else None
        n_inside = inside[own].sum(axis=1)
        in_own = inside[own, at] if at is not None else np.zeros(int(own.sum()), bool)
        others = n_inside - in_own
        also = {c: int(inside[own, j].sum()) for j, c in enumerate(classes) if c != name}
        per_class[name] = {
            "n": int(own.sum()),
            "has_region": at is not None,
            "n_corpus": hoods.regions[name].n if at is not None else None,
            "reliable": hoods.regions[name].reliable if at is not None else None,
            "inside_own": int(in_own.sum()),
            "only_own": int((in_own & (others == 0)).sum()),
            "own_and_other": int((in_own & (others > 0)).sum()),
            "other_only": int((~in_own & (others > 0)).sum()),
            "none": int((n_inside == 0).sum()),
            "also_inside": {c: v for c, v in also.items() if v},
            "picked_own": {rule: int((pick[own] == (-1 if at is None else at)).sum())
                           for rule, pick in picks.items()},
            # Every graph, of any class, the rule assigns to this one -- to none,
            # for benign -- so precision can be read off beside recall.
            "predicted_as": {rule: (int((pick == (-1 if at is None else at)).sum())
                                    if at is not None or name == BENIGN else 0)
                             for rule, pick in picks.items()},
        }

    def named(i: int) -> str | None:
        return None if i < 0 else classes[i]

    graphs = []
    for row in np.flatnonzero(labels != BENIGN):
        at = np.flatnonzero(inside[row])
        graphs.append({
            "index": int(row),
            "label": labels[row],
            # Deepest first, so the list reads as the ratio rule would rank it.
            "inside": [classes[i] for i in at[np.argsort(ratios[row, at])]],
            "pick": {rule: named(int(pick[row])) for rule, pick in picks.items()},
            "own_ratio": (_finite(float(ratios[row, classes.index(labels[row])]))
                          if labels[row] in hoods.regions else None),
        })
    return {**hoods.to_dict(), "tiebreaks": list(TIEBREAKS),
            "classes": per_class, "graphs": graphs}


def _share(mask: np.ndarray) -> float | None:
    return float(mask.mean()) if mask.size else None


def report(run_dir, *, ks: tuple[int, ...] = (1, 3, 5, 10),
           qs: tuple[float, ...] = (0.9, 0.95, 0.99), tol: float = DEFAULT_TOL,
           space: str = "trained") -> dict:
    """Fit the regions on a run's corpus and score them on its held-out split.

    Every (k, q), so the defaults are picked from data rather than asserted.
    """
    from pathlib import Path

    run_dir = Path(run_dir)
    with np.load(run_dir / "gallery.npz", allow_pickle=False) as data:
        corpus, corpus_labels = data[f"emb_{space}"], data["labels"]
    with np.load(run_dir / "embeddings.npz", allow_pickle=False) as data:
        test, test_labels = data[f"emb_{space}"], data["labels"]

    runs = []
    for q in qs:
        for k in ks:
            fitted = Neighbourhoods.fit(corpus, corpus_labels, k=k, q=q, tol=tol)
            runs.append(validate(fitted, test, test_labels))
    return {"run": run_dir.name, "space": space, "tol": tol,
            "defaults": {"k": DEFAULT_K, "q": DEFAULT_Q, "tol": DEFAULT_TOL},
            "runs": runs}


def summarise(result: dict) -> str:
    """The sweep as a table, then the default configuration class by class."""

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else float("nan")

    lines = [f"neighbourhoods: {result['run']} ({result['space']}, tol={result['tol']})", "",
             "   k     q   coverage  +fringe  intrusion(attack)  intrusion(benign)",
             "  (means over classes with >= %d corpus members and a held-out graph)" % RELIABLE_N]
    for run in result["runs"]:
        rows = [c for c in run["classes"].values() if c["reliable"] and c["n_test"]]
        lines.append(
            f"  {run['k']:>2} {run['q']:>5.2f}"
            f"   {mean(c['coverage'] for c in rows):>7.3f}  {mean(c['coverage_with_fringe'] for c in rows):>7.3f}"
            f"   {mean(c['intrusion_attack'] for c in rows):>16.3f}  {mean(c['intrusion_benign'] for c in rows):>17.3f}")

    defaults = result["defaults"]
    for run in result["runs"]:
        if run["q"] != defaults["q"] or run["k"] != defaults["k"]:
            continue
        lines += ["", f"  k={run['k']}, q={run['q']}",
                  "    class                    n  test       tau  coverage  +fringe  intr(att)  intr(ben)"]
        for name, c in run["classes"].items():
            def fmt(v):
                return "      -" if v is None else f"{v:7.3f}"
            flag = "" if c["reliable"] else "  (few members)"
            lines.append(
                f"    {name:<22} {c['n']:>4} {c['n_test']:>5} {c['tau']:>9.3f}  {fmt(c['coverage'])}"
                f"  {fmt(c['coverage_with_fringe'])}    {fmt(c['intrusion_attack'])}    "
                f"{fmt(c['intrusion_benign'])}{flag}")
    return "\n".join(lines)


def held_out_membership(run_dir, *, fitted: Neighbourhoods | None = None,
                        space: str = "trained", gallery=None) -> dict:
    """Every held-out graph of a run against every region.

    Needs only the stored vectors, not the model, so it can be asked of a run
    without starting an explain worker. `fitted` reuses regions already fitted
    on the same corpus. `gallery` fits them on another corpus instead -- a
    cleaned knowledge base's `gallery.npz` -- scoring the same held-out split.
    """
    from pathlib import Path

    run_dir = Path(run_dir)
    if fitted is None:
        with np.load(Path(gallery) if gallery else run_dir / "gallery.npz",
                     allow_pickle=False) as data:
            fitted = Neighbourhoods.fit(data[f"emb_{space}"], data["labels"])
    with np.load(run_dir / "embeddings.npz", allow_pickle=False) as data:
        vectors, labels = data[f"emb_{space}"], data["labels"]
    return membership(fitted, vectors, labels)
