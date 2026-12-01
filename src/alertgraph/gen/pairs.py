"""Pair sampling -- where the training objective actually lives.

Similar (+1): two different graphs carrying the same attack label.
Dissimilar (-1): benign vs attack, or attack class A vs attack class B.
Never emitted at all: benign vs benign.

That last omission is deliberate and is the point of the whole scheme. "Benign"
is not a phenomenon, it is the absence of one; the benign graphs in this corpus
are web traffic, mail, cron, ssh logins and noise, and there is no reason they
should share a region of the space. Asking for that would be a false claim, and
since benign is ~98% of every scenario it would also be almost the only thing
the loss ever saw.

When the dataset pools several scenario files, every pair also records whether
its two graphs came from the same file or from different ones, and
`PairConfig.p_cross_scenario` steers how often each happens. Both matter, for
different reasons: a same-file pair can be linked by a shared IP or hostname, so
on its own it measures how well the model recognises an *estate*; a cross-file
pair shares none of that, so it is the one that measures whether the model
recognises the *activity*. Training on both and reporting them apart is what
keeps the two from being confused for each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import BENIGN, PairConfig

POSITIVE = 1
NEGATIVE = -1


@dataclass(slots=True)
class PairBatch:
    """Graph indices laid out for `reshape_and_split_tensor(v, 2)`.

    `flat` is interleaved `[a0, b0, a1, b1, ...]`: the model embeds it as one
    batch and the split pulls the two sides back apart aligned.
    """

    left: np.ndarray    # [n] graph indices
    right: np.ndarray   # [n] graph indices
    labels: np.ndarray  # [n] of +1 / -1
    # Which rule produced each negative, so evaluation can report benign-vs-attack
    # and attack-vs-attack separately. "same_attack" for positives.
    kinds: np.ndarray
    # "same_file" / "cross_file" per pair, read off the drawn graphs rather than
    # off the intent, so a fallback draw is recorded as what it actually was.
    # "" when the dataset carries no scenario labels.
    origins: np.ndarray = field(default_factory=lambda: np.empty(0, dtype="<U1"))

    def __post_init__(self) -> None:
        if len(self.origins) != len(self.left):
            self.origins = np.full(len(self.left), "", dtype="<U11")

    @property
    def flat(self) -> np.ndarray:
        out = np.empty(len(self.left) * 2, dtype=np.int64)
        out[0::2] = self.left
        out[1::2] = self.right
        return out

    def __len__(self) -> int:
        return len(self.left)


class PairSampler:
    """Draws pairs from one split, never crossing into another."""

    def __init__(
        self,
        indices: np.ndarray,
        labels: np.ndarray,
        config: PairConfig,
        seed: int = 0,
        scenarios: np.ndarray | None = None,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.indices = np.asarray(indices)

        by_class: dict[str, list[int]] = {}
        for i in self.indices:
            by_class.setdefault(str(labels[i]), []).append(int(i))
        self.by_class = {k: np.asarray(v) for k, v in sorted(by_class.items())}

        self.benign = self.by_class.get(BENIGN, np.empty(0, dtype=np.int64))
        self.attack_classes = tuple(k for k in self.by_class if k != BENIGN)
        self.attacks = (
            np.concatenate([self.by_class[k] for k in self.attack_classes])
            if self.attack_classes else np.empty(0, dtype=np.int64)
        )
        # A class needs two members before it can supply a positive pair at all.
        self.positive_classes = tuple(
            k for k in self.attack_classes if len(self.by_class[k]) >= 2
        )

        # -- scenario bookkeeping ------------------------------------------
        # A dataset with no scenario labels (one build run) leaves all of this
        # empty and every draw falls through to the flat path below.
        self.scenarios = None
        if scenarios is not None and any(str(s) for s in np.asarray(scenarios)[self.indices]):
            self.scenarios = np.asarray(scenarios)
        self.by_class_scenario: dict[str, dict[str, np.ndarray]] = {}
        self.benign_by_scenario: dict[str, np.ndarray] = {}
        self.attacks_by_scenario: dict[str, np.ndarray] = {}
        if self.scenarios is not None:
            self.by_class_scenario = {
                cls: self._group_by_scenario(pool) for cls, pool in self.by_class.items()
            }
            self.benign_by_scenario = self.by_class_scenario.get(BENIGN, {})
            self.attacks_by_scenario = self._group_by_scenario(self.attacks)

    def _group_by_scenario(self, pool: np.ndarray) -> dict[str, np.ndarray]:
        groups: dict[str, list[int]] = {}
        for i in pool:
            groups.setdefault(str(self.scenarios[i]), []).append(int(i))
        return {k: np.asarray(v) for k, v in sorted(groups.items())}

    # -- availability ------------------------------------------------------

    @property
    def can_sample_positive(self) -> bool:
        return bool(self.positive_classes)

    @property
    def can_sample_cross_attack(self) -> bool:
        return len(self.attack_classes) >= 2

    @property
    def steers_scenarios(self) -> bool:
        return self.scenarios is not None and self.config.p_cross_scenario is not None

    def describe(self) -> dict:
        out = {
            "n_graphs": int(len(self.indices)),
            "n_benign": int(len(self.benign)),
            "n_attack": int(len(self.attacks)),
            "attack_classes": list(self.attack_classes),
            "positive_classes": list(self.positive_classes),
            "class_sizes": {k: int(len(v)) for k, v in self.by_class.items()},
        }
        if self.scenarios is not None:
            out["scenarios"] = sorted(self.attacks_by_scenario | self.benign_by_scenario)
            out["p_cross_scenario"] = self.config.p_cross_scenario
            # Which classes can supply a cross-file positive at all: a class
            # living in one file only can never be asked that question.
            out["classes_in_multiple_files"] = [
                cls for cls in self.positive_classes
                if len(self.by_class_scenario.get(cls, {})) >= 2
            ]
        return out

    # -- drawing -----------------------------------------------------------

    def _draw(
        self,
        left: dict[str, np.ndarray],
        right: dict[str, np.ndarray],
        flat_left: np.ndarray,
        flat_right: np.ndarray,
        *,
        distinct: bool,
    ) -> tuple[int, int]:
        """One index from each side, steering how often the two share a file.

        `distinct` is set when both sides are the same pool and the pair would
        otherwise be a graph with itself. Whichever way the coin lands, a draw
        that cannot be honoured (a class present in only one file, or a file
        holding only one member of it) falls back to the other rather than
        failing -- the recorded origin is read off the result, so a fallback
        never reports as something it was not.
        """
        if not self.steers_scenarios:
            if distinct:
                a, b = self.rng.choice(len(flat_left), size=2, replace=False)
                return int(flat_left[a]), int(flat_left[b])
            return int(self.rng.choice(flat_left)), int(self.rng.choice(flat_right))

        # Scenarios are drawn uniformly, not in proportion to how many graphs
        # each holds -- the same choice `uniform_over_classes` makes one level
        # up, for the same reason. harrison holds six times the attacks of any
        # other file, and weighting by size would make most "cross-file" pairs
        # a harrison graph against a harrison graph's neighbour.
        shared = [s for s in left if s in right and (not distinct or len(left[s]) >= 2)]
        crossed = [(s, t) for s in left for t in right if s != t]
        want_cross = self.rng.random() < self.config.p_cross_scenario

        if want_cross and crossed:
            s, t = crossed[int(self.rng.integers(len(crossed)))]
        elif shared:
            s = t = shared[int(self.rng.integers(len(shared)))]
        elif crossed:
            s, t = crossed[int(self.rng.integers(len(crossed)))]
        else:
            # Neither is available: one file, and it cannot supply two distinct
            # members. The flat path raises the same error it always would.
            if distinct:
                a, b = self.rng.choice(len(flat_left), size=2, replace=False)
                return int(flat_left[a]), int(flat_left[b])
            return int(self.rng.choice(flat_left)), int(self.rng.choice(flat_right))

        if s == t and distinct:
            a, b = self.rng.choice(len(left[s]), size=2, replace=False)
            return int(left[s][a]), int(left[s][b])
        return int(self.rng.choice(left[s])), int(self.rng.choice(right[t]))

    def _positive(self) -> tuple[int, int]:
        if self.config.uniform_over_classes:
            cls = self.positive_classes[self.rng.integers(len(self.positive_classes))]
        else:
            weights = np.asarray([len(self.by_class[c]) for c in self.positive_classes], float)
            cls = self.positive_classes[self.rng.choice(len(self.positive_classes),
                                                        p=weights / weights.sum())]
        pool = self.by_class[cls]
        groups = self.by_class_scenario.get(cls, {})
        return self._draw(groups, groups, pool, pool, distinct=True)

    def _negative(self) -> tuple[int, int, str]:
        benign_ok = len(self.benign) > 0 and len(self.attacks) > 0
        cross_ok = self.can_sample_cross_attack
        if benign_ok and (not cross_ok or self.rng.random() < self.config.p_benign_negative):
            a, b = self._draw(self.benign_by_scenario, self.attacks_by_scenario,
                              self.benign, self.attacks, distinct=False)
            return a, b, "benign_attack"
        if not cross_ok:
            raise ValueError(
                "cannot draw a negative pair: need benign graphs plus attacks, "
                "or at least two attack classes"
            )
        i, j = self.rng.choice(len(self.attack_classes), size=2, replace=False)
        first, second = self.attack_classes[i], self.attack_classes[j]
        a, b = self._draw(self.by_class_scenario.get(first, {}),
                          self.by_class_scenario.get(second, {}),
                          self.by_class[first], self.by_class[second], distinct=False)
        return a, b, "attack_attack"

    def _origins(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.scenarios is None:
            return np.full(len(left), "", dtype="<U11")
        same = self.scenarios[left] == self.scenarios[right]
        return np.where(same, "same_file", "cross_file").astype("<U11")

    def sample(self, n_pairs: int) -> PairBatch:
        """`n_pairs` pairs, half positive and half negative."""
        if not self.can_sample_positive:
            raise ValueError(
                "no attack class in this split has two graphs, so no positive "
                "pair exists -- raise --max-benign's counterpart or pick a "
                "scenario with more attacks"
            )
        n_pos = n_pairs // 2
        n_neg = n_pairs - n_pos
        left, right, labels, kinds = [], [], [], []
        for _ in range(n_pos):
            a, b = self._positive()
            left.append(a); right.append(b); labels.append(POSITIVE); kinds.append("same_attack")
        for _ in range(n_neg):
            a, b, kind = self._negative()
            left.append(a); right.append(b); labels.append(NEGATIVE); kinds.append(kind)

        order = self.rng.permutation(n_pairs)
        left = np.asarray(left, np.int64)[order]
        right = np.asarray(right, np.int64)[order]
        return PairBatch(
            left=left,
            right=right,
            labels=np.asarray(labels, np.int64)[order],
            kinds=np.asarray(kinds)[order],
            origins=self._origins(left, right),
        )


def fixed_pairs(
    indices: np.ndarray,
    labels: np.ndarray,
    config: PairConfig,
    n_pairs: int,
    seed: int,
    scenarios: np.ndarray | None = None,
) -> PairBatch:
    """One frozen pair set, so a metric is comparable across training steps."""
    return PairSampler(indices, labels, config, seed=seed,
                       scenarios=scenarios).sample(n_pairs)
