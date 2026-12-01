"""The mean silhouette of a labelled point set, kept up to date under point replacements.

The knowledge-base cleaning search (`kb_cleaning.py`) asks the same question
thousands of times per step: if graph g's embedding were replaced by z', what
would the mean silhouette of every training attack graph become? Recomputing
it from scratch is O(N^2) per candidate. This keeps the state that makes it
O(N) instead:

    D[i, j]   Euclidean distance between points i and j (0 on the diagonal)
    S[i, c]   sum of D[i, j] over the members j of class c, j != i

From S, every point's silhouette follows directly -- the standard definition,
as in `sklearn.metrics.silhouette_samples`:

    a(i) = S[i, own] / (n_own - 1)
    b(i) = min over other classes c of S[i, c] / n_c
    s(i) = (b - a) / max(a, b)      and 0 for a member of a singleton class

Two objectives read off the same s(i). `mean` is the plain mean over points,
as `sklearn.metrics.silhouette_score` reports it. `balanced` is the mean over
classes of each class's mean silhouette, so a class of 4 graphs weighs as much
as one of 300; classes of one member are left out, since their s(i) is 0 by
definition and nothing can move it. Both are a weighted sum of s(i), which is
what lets one scoring pass serve either.

Replacing point g (class c) by z' changes S in exactly two places: column c,
by d'(i) - D[i, g] for every i != g, and row g, which is rebuilt from the new
distances d'. `score_candidates` evaluates that for a whole block of
hypothetical replacements at once without applying any of them; `replace`
applies one. Everything is float64 torch, on whatever device the caller picks.
"""

from __future__ import annotations

import numpy as np
import torch

DTYPE = torch.float64


def distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distances, by differences rather than the |a|^2 + |b|^2 - 2ab
    expansion, so a near-duplicate pair comes out near 0 rather than at the
    square root of a rounding error."""
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def _values(S: torch.Tensor, own: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """s(i) from class distance sums. `S` is (..., N, C), `own` (N,) class ids."""
    own_n = n[own]
    a = S.gather(-1, own.expand(*S.shape[:-1]).unsqueeze(-1)).squeeze(-1) \
        / (own_n - 1).clamp_min(1)
    other = (S / n).clone()
    other.scatter_(-1, own.expand(*S.shape[:-1]).unsqueeze(-1), float("inf"))
    b = other.min(-1).values
    return _combine(a, b, own_n)


def _combine(a: torch.Tensor, b: torch.Tensor, own_n: torch.Tensor) -> torch.Tensor:
    """(b - a) / max(a, b), with sklearn's conventions: 0 for a singleton's
    member, and 0 where a = b = 0 (or there is no other class to be near)."""
    s = (b - a) / torch.maximum(a, b)
    s = torch.where(torch.isfinite(s), s, torch.zeros_like(s))
    return torch.where(own_n > 1, s, torch.zeros_like(s))


OBJECTIVES = ("mean", "balanced")


def objective_weights(y: torch.Tensor, n: torch.Tensor, objective: str) -> torch.Tensor:
    """Per-point weights w with objective = sum_i w_i s(i)."""
    if objective == "mean":
        return torch.full(y.shape, 1.0 / len(y), dtype=DTYPE, device=y.device)
    if objective == "balanced":
        counted = n > 1
        if not bool(counted.any()):
            return torch.zeros(y.shape, dtype=DTYPE, device=y.device)
        per_class = torch.where(counted, 1.0 / (n * counted.sum()), torch.zeros_like(n))
        return per_class[y]
    raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")


class SilhouetteState:
    """Embeddings, their distance matrix and per-class distance sums."""

    def __init__(self, Z, labels, n_classes: int | None = None,
                 device: str | torch.device = "cpu", objective: str = "mean") -> None:
        self.device = torch.device(device)
        self.Z = torch.as_tensor(np.asarray(Z), dtype=DTYPE).to(self.device).clone()
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.long).to(self.device)
        n_classes = int(n_classes if n_classes is not None else int(self.y.max()) + 1)
        self.M = torch.nn.functional.one_hot(self.y, n_classes).to(DTYPE)
        self.n = self.M.sum(0)
        if (self.n == 0).any():
            raise ValueError("every class needs at least one member")
        self.objective_name = objective
        self.w = objective_weights(self.y, self.n, objective)
        self.D, self.S = self._full()

    @property
    def N(self) -> int:
        return int(self.Z.shape[0])

    @property
    def C(self) -> int:
        return int(self.M.shape[1])

    def _full(self) -> tuple[torch.Tensor, torch.Tensor]:
        D = distances(self.Z, self.Z)
        D.fill_diagonal_(0.0)
        return D, D @ self.M

    # -- reading ------------------------------------------------------------

    def point_values(self) -> torch.Tensor:
        return _values(self.S, self.y, self.n)

    def mean(self) -> float:
        return float(self.point_values().mean())

    def balanced(self) -> float:
        """Mean over classes (of two or more members) of the class mean."""
        return float(self.point_values() @ objective_weights(self.y, self.n, "balanced"))

    def objective(self) -> float:
        """The quantity the search maximises: `mean` or `balanced`."""
        return float(self.point_values() @ self.w)

    def per_class(self) -> torch.Tensor:
        """Mean silhouette of each class's members, (C,)."""
        return (self.point_values() @ self.M) / self.n

    # -- what-if ------------------------------------------------------------

    def score_candidates(self, owner: torch.Tensor, CD: torch.Tensor,
                         valid: torch.Tensor | None = None,
                         chunk_rows: int = 4096) -> torch.Tensor:
        """The objective after each single hypothetical replacement.

        Candidate k replaces point `owner[k]` by a vector whose distances to
        the current points are `CD[k]` (its entry at `owner[k]` itself, the
        distance to the point it replaces, is ignored). Returns (K,), -inf for
        candidates not `valid`. Nothing in the state changes.
        """
        K = int(owner.shape[0])
        out = torch.full((K,), float("-inf"), dtype=DTYPE, device=self.device)
        if K == 0:
            return out
        valid = torch.ones(K, dtype=torch.bool, device=self.device) if valid is None else valid
        own_n = self.n[self.y]
        a_now = self.S.gather(1, self.y[:, None]).squeeze(1) / (own_n - 1).clamp_min(1)
        # Per point, the nearest other class by mean distance, and the second
        # nearest: "the nearest other class except c" is one or the other.
        other = self.S / self.n
        other.scatter_(1, self.y[:, None], float("inf"))
        two = other.topk(min(2, self.C), dim=1, largest=False)
        b_now = two.values[:, 0]
        second = (two.values[:, 1] if self.C > 1
                  else torch.full_like(b_now, float("inf")))

        owner_class = self.y[owner]
        for c in range(self.C):
            rows = torch.nonzero(valid & (owner_class == c)).squeeze(1)
            if rows.numel() == 0:
                continue
            n_c = self.n[c]
            in_c = self.y == c
            # min over classes other than i's own and c.
            b_excl = torch.where(two.indices[:, 0] == c, second, b_now)
            for start in range(0, rows.numel(), int(chunk_rows)):
                at = rows[start:start + int(chunk_rows)]
                g = owner[at]
                cd = CD[at]
                # New S[i, c] for every i != g.
                col = self.S[:, c][None, :] - self.D[g] + cd
                a_in = col / (n_c - 1).clamp_min(1)
                b_out = torch.minimum(b_excl[None, :], col / n_c)
                a = torch.where(in_c[None, :], a_in, a_now[None, :])
                b = torch.where(in_c[None, :], b_now[None, :], b_out)
                s = _combine(a, b, own_n[None, :])
                # Row g, rebuilt from the candidate's distances.
                cd_g = cd.gather(1, g[:, None]).squeeze(1)
                Sg = cd @ self.M
                Sg[:, c] -= cd_g
                a_g = Sg[:, c] / (n_c - 1).clamp_min(1)
                og = Sg / self.n
                og[:, c] = float("inf")
                s_g = _combine(a_g, og.min(1).values, n_c.expand_as(a_g))
                w_g = self.w[g]
                out[at] = s @ self.w - s.gather(1, g[:, None]).squeeze(1) * w_g + s_g * w_g
        return out

    # -- applying -----------------------------------------------------------

    def replace(self, g: int, z_new, d_new: torch.Tensor | None = None) -> None:
        """Point g becomes `z_new`. `d_new` are its distances to the current
        points, if already known (the entry at g is ignored)."""
        z_new = torch.as_tensor(z_new, dtype=DTYPE, device=self.device)
        if d_new is None:
            d_new = distances(z_new[None, :], self.Z)[0]
        d_new = d_new.to(DTYPE).clone()
        d_new[g] = 0.0
        c = int(self.y[g])
        self.S[:, c] += d_new - self.D[:, g]
        self.D[g, :] = d_new
        self.D[:, g] = d_new
        self.S[g, :] = d_new @ self.M
        self.Z[g] = z_new

    # -- checking -----------------------------------------------------------

    def check(self, atol: float = 1e-6, *, against_sklearn: bool = True) -> dict:
        """Compare the incremental state with a recompute from Z, and the mean
        with sklearn. Raises AssertionError past `atol`; returns the gaps."""
        D, S = self._full()
        gaps = {
            "D": float((D - self.D).abs().max()),
            "S": float(((S - self.S).abs() / self.n.clamp_min(1)).max()),
        }
        values = _values(S, self.y, self.n)
        gaps["mean"] = abs(float(values.mean()) - self.mean())
        gaps["objective"] = abs(float(values @ self.w) - self.objective())
        if against_sklearn and len(torch.unique(self.y)) >= 2 and self.N > self.C:
            from sklearn.metrics import silhouette_score

            reference = float(silhouette_score(self.Z.cpu().numpy(), self.y.cpu().numpy(),
                                               metric="euclidean"))
            gaps["sklearn"] = abs(reference - self.mean())
        bad = {k: v for k, v in gaps.items() if not v <= atol}
        if bad:
            raise AssertionError(f"incremental silhouette state drifted: {bad}")
        return gaps

    def resync(self) -> None:
        """Rebuild D and S from Z, dropping accumulated rounding."""
        self.D, self.S = self._full()
