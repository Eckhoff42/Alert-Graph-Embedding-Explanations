"""Density-Based Clustering Validation (DBCV), kept exact under point replacements.

DBCV (Moulavi et al., SDM 2014) scores a labelling by density rather than by
mean distances: a class is good when the sparsest part of its own density
skeleton is still denser than the gap to the nearest other class. The
definitions follow `hdbscan.validity.validity_index`:

    core(o)      = ( sum_{p in C, d(o,p) > 0} d(o,p)^-dim / (n_C - 1) )^(-1/dim)
    mreach(a, b) = max(core(a), core(b), d(a, b))
    MST          the minimum spanning tree of a class over mreach
    internal     MST nodes of degree > 1; internal edges join two of them
    DSC(C)       density sparseness: the largest internal edge of C's MST
                 (every MST edge when no edge is internal)
    DSPC(Ci, Cj) density separation: the smallest mreach between an internal
                 node of Ci and an internal node of Cj
    V(C)         = (min_j DSPC(C, Cj) - DSC(C)) / max(min_j DSPC(C, Cj), DSC(C))
    DBCV         = sum_C |C| / N * V(C)

`dim` is the dimension of the space (128 here), which makes the core distance
a soft nearest-neighbour distance. Where the definition is silent this
chooses, and says so:

  - a class of one graph is noise: it has no validity, counts in N, and is
    nobody's separation partner;
  - a class whose MST has no internal node (two members) uses every member;
  - a point with no nonzero distance to its class has core distance 0;
  - the MST is Prim's from the class's first member, with ties going to the
    lowest index and an edge recorded against its true parent. Mutual
    reachability ties whenever a core distance dominates (max(core(a), core(b),
    d(a, b)) is core(a) along many edges), so the tree is not unique and
    DBCV's internal nodes, and its value, depend on this rule. hdbscan's
    `validity_index` records each edge against the previously added node
    instead of its parent, so its internal nodes can differ from these.

Replacing the point of graph g (class c) moves only class c's core
distances, MST and sparseness, and class c's separation to every other
class: every other class's own structure is computed within that class. So
`score_candidates` rebuilds exactly that for a block of hypothetical
replacements at once -- core distances, mutual reachability and a batched
Prim over the block -- and keeps every other number.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .silhouette import DTYPE, distances

INF = float("inf")


def core_distances(Dc: torch.Tensor, dim: int) -> torch.Tensor:
    """(..., n, n) within-class distances -> (..., n) all-points core distances.

    Computed in log space: d^-128 under- and overflows float64 well inside
    the range of distances an embedding produces.
    """
    n = Dc.shape[-1]
    positive = Dc > 0
    logd = torch.log(torch.where(positive, Dc, torch.ones_like(Dc)))
    terms = torch.where(positive, -dim * logd, torch.full_like(Dc, -INF))
    lse = torch.logsumexp(terms, dim=-1)
    core = torch.exp(-(lse - math.log(n - 1)) / dim)
    return torch.where(torch.isfinite(lse), core, torch.zeros_like(core))


def mutual_reachability(Dc: torch.Tensor, core: torch.Tensor) -> torch.Tensor:
    return torch.maximum(Dc, torch.maximum(core[..., :, None], core[..., None, :]))


def prim(row, B: int, n: int, dtype, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Prim's algorithm over weights given one row at a time.

    `row(v)` returns, for a (B,) tensor of node ids, the (B, n) weights from
    each batch member's node v to every node. Taking rows rather than a
    (B, n, n) tensor lets a whole class's candidates, each with its own
    weights, share one pass. Returns (B, n) internal-node masks and (B,)
    density sparseness. Ties go to the lowest index.
    """
    if n < 2:
        return (torch.ones(B, n, dtype=torch.bool, device=device),
                torch.zeros(B, dtype=dtype, device=device))
    in_tree = torch.zeros(B, n, dtype=torch.bool, device=device)
    in_tree[:, 0] = True
    best = row(torch.zeros(B, dtype=torch.long, device=device)).clone()
    best[:, 0] = INF
    parent = torch.zeros(B, n, dtype=torch.long, device=device)
    U = torch.empty(B, n - 1, dtype=torch.long, device=device)
    V = torch.empty(B, n - 1, dtype=torch.long, device=device)
    weight = torch.empty(B, n - 1, dtype=dtype, device=device)
    # gather/scatter rather than `x[rows, v] = ...`: indexed assignment of a
    # Python scalar copies it to the device and synchronises, every iteration.
    for t in range(n - 1):
        v = best.argmin(1)
        v1 = v[:, None]
        weight[:, t] = best.gather(1, v1).squeeze(1)
        U[:, t] = parent.gather(1, v1).squeeze(1)
        V[:, t] = v
        in_tree.scatter_(1, v1, True)
        w = row(v)
        closer = (w < best) & ~in_tree
        best = torch.where(closer, w, best)
        parent = torch.where(closer, v[:, None].expand(-1, n), parent)
        best = best.masked_fill(in_tree, INF)

    degree = torch.zeros(B, n, dtype=dtype, device=device)
    ones = torch.ones_like(weight)
    degree.scatter_add_(1, U, ones)
    degree.scatter_add_(1, V, ones)
    internal = degree > 1
    edge_internal = internal.gather(1, U) & internal.gather(1, V)
    sparse_internal = torch.where(edge_internal, weight, torch.full_like(weight, -INF)).max(1).values
    sparse = torch.where(edge_internal.any(1), sparse_internal, weight.max(1).values)
    # No internal node at all (two members): every member stands in.
    internal = internal | ~internal.any(1, keepdim=True)
    return internal, sparse


def mst_internal(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`prim` over a (B, n, n) weight tensor; the diagonal is ignored."""
    B, n, _ = W.shape
    rows = torch.arange(B, device=W.device)
    return prim(lambda v: W[rows, v], B, n, W.dtype, W.device)


def log_terms(Dc: torch.Tensor, dim: int) -> torch.Tensor:
    """-dim * log d, and -inf where d = 0 (the diagonal, and duplicates)."""
    positive = Dc > 0
    return torch.where(positive, -dim * torch.log(torch.where(positive, Dc, torch.ones_like(Dc))),
                       torch.full_like(Dc, -INF))


def leave_one_out_lse(T: torch.Tensor) -> torch.Tensor:
    """(n, n) -> (n, n): entry [a, g] is the logsumexp of row a without column g.

    From prefix and suffix log-cumulative sums, so nothing is subtracted and
    a dominant term (the nearest neighbour) leaves no cancellation behind.
    """
    n = T.shape[1]
    pre = torch.logcumsumexp(T, dim=1)
    suf = torch.logcumsumexp(T.flip(1), dim=1).flip(1)
    neg = torch.full((T.shape[0], 1), -INF, dtype=T.dtype, device=T.device)
    left = torch.cat([neg, pre[:, :-1]], dim=1)
    right = torch.cat([suf[:, 1:], neg], dim=1)
    out = torch.logaddexp(left, right)
    # logaddexp(-inf, -inf) is nan on some builds; it means "nothing left".
    return torch.where(torch.isnan(out), torch.full_like(out, -INF), out) if n else out


def core_from_lse(lse: torch.Tensor, n: int, dim: int) -> torch.Tensor:
    core = torch.exp(-(lse - math.log(n - 1)) / dim)
    return torch.where(torch.isfinite(lse), core, torch.zeros_like(core))


def validity(min_sep: torch.Tensor, sparse: torch.Tensor) -> torch.Tensor:
    v = (min_sep - sparse) / torch.maximum(min_sep, sparse)
    return torch.where(torch.isfinite(v), v, torch.zeros_like(v))


class DBCVState:
    """Per-class core distances, internal nodes, sparseness and the separation matrix."""

    def __init__(self, Z, labels, n_classes: int | None = None,
                 device: str | torch.device = "cpu", dim: int | None = None,
                 chunk: int = 4096) -> None:
        self.device = torch.device(device)
        self.Z = torch.as_tensor(np.asarray(Z), dtype=DTYPE).to(self.device).clone()
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.long).to(self.device)
        self.C = int(n_classes if n_classes is not None else int(self.y.max()) + 1)
        self.dim = int(dim or self.Z.shape[1])
        self.chunk = max(1, int(chunk))
        self.members = [torch.nonzero(self.y == c).squeeze(1) for c in range(self.C)]
        self.n = torch.tensor([len(m) for m in self.members], dtype=DTYPE, device=self.device)
        self.clusters = [c for c in range(self.C) if len(self.members[c]) >= 2]
        self.pos = torch.empty(len(self.y), dtype=torch.long, device=self.device)
        for m in self.members:
            self.pos[m] = torch.arange(len(m), device=self.device)
        self._rebuild()

    @property
    def N(self) -> int:
        return int(self.Z.shape[0])

    # -- building ---------------------------------------------------------------

    def _rebuild(self) -> None:
        self.D = distances(self.Z, self.Z)
        self.D.fill_diagonal_(0.0)
        self.core = torch.zeros(self.N, dtype=DTYPE, device=self.device)
        self.internal = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.sparse = torch.zeros(self.C, dtype=DTYPE, device=self.device)
        self.SEP = torch.full((self.C, self.C), INF, dtype=DTYPE, device=self.device)
        self.excl: dict[int, torch.Tensor] = {}
        for c in self.clusters:
            self._class(c)
        for a, i in enumerate(self.clusters):
            for j in self.clusters[a + 1:]:
                self.SEP[i, j] = self.SEP[j, i] = self._sep(i, j)

    def _class(self, c: int) -> None:
        m = self.members[c]
        Dc = self.D[m][:, m]
        core = core_distances(Dc, self.dim)
        self.excl[c] = leave_one_out_lse(log_terms(Dc, self.dim))
        internal, sparse = mst_internal(mutual_reachability(Dc, core)[None])
        self.core[m] = core
        self.internal[m] = internal[0]
        self.sparse[c] = sparse[0]

    def _sep(self, i: int, j: int) -> torch.Tensor:
        a = self.members[i][self.internal[self.members[i]]]
        b = self.members[j][self.internal[self.members[j]]]
        mr = torch.maximum(self.D[a][:, b],
                           torch.maximum(self.core[a][:, None], self.core[b][None, :]))
        return mr.min()

    # -- reading ----------------------------------------------------------------

    def per_class(self) -> torch.Tensor:
        """V(C) per class, 0 for noise classes."""
        out = torch.zeros(self.C, dtype=DTYPE, device=self.device)
        if len(self.clusters) < 2:
            return out
        idx = torch.tensor(self.clusters, device=self.device)
        min_sep = self.SEP[idx].min(1).values
        out[idx] = validity(min_sep, self.sparse[idx])
        return out

    def objective(self) -> float:
        return float((self.per_class() * self.n).sum() / self.N)

    def mean(self) -> float:  # the name the search reads its objective by
        return self.objective()

    # -- what-if ----------------------------------------------------------------

    def score_candidates(self, owner: torch.Tensor, CD: torch.Tensor,
                         valid: torch.Tensor | None = None,
                         chunk_rows: int | None = None) -> torch.Tensor:
        """DBCV after each single hypothetical replacement; -inf where not valid.

        Per class c, everything a candidate does not touch is computed once:
        each member's log-sum-exp with any one class-mate left out (so a
        candidate's core distances are one logaddexp each), and each member's
        nearest internal point of every other class in mutual-reachability
        terms, min_b max(d(a, b), core(b)) -- since max(core(a), .) commutes
        with the min, the separation is then max(core'(a), that) minimised
        over the candidate's internal nodes. Prim's runs once per class over
        all of its candidates, building each candidate's rows on the fly.
        """
        K = int(owner.shape[0])
        out = torch.full((K,), -INF, dtype=DTYPE, device=self.device)
        if K == 0:
            return out
        valid = torch.ones(K, dtype=torch.bool, device=self.device) if valid is None else valid
        current = self.objective()
        owner_class = self.y[owner]
        log_n = {c: math.log(len(self.members[c]) - 1) for c in self.clusters}

        for c in range(self.C):
            rows_all = torch.nonzero(valid & (owner_class == c)).squeeze(1)
            if rows_all.numel() == 0:
                continue
            if c not in self.clusters:
                # Noise moves nothing DBCV reads.
                out[rows_all] = current
                continue
            m = self.members[c]
            n_c = len(m)
            Dcc = self.D[m][:, m]
            excl = self.excl[c]
            others = []
            for j in self.clusters:
                if j == c:
                    continue
                b = self.members[j][self.internal[self.members[j]]]
                keep = [k for k in self.clusters if k not in (j, c)]
                sep_excl = (self.SEP[j, torch.tensor(keep, device=self.device)].min()
                            if keep else torch.tensor(INF, dtype=DTYPE, device=self.device))
                # Each member a of c: min over b of max(d(a, b), core(b)).
                reach = torch.maximum(self.D[m][:, b], self.core[b][None, :]).min(1).values
                others.append((j, b, self.core[b], reach, sep_excl))

            for start in range(0, rows_all.numel(), self.chunk):
                at = rows_all[start:start + self.chunk]
                B = len(at)
                ar = torch.arange(B, device=self.device)
                gpos = self.pos[owner[at]]
                cd = CD[at]
                cd_c = cd[:, m].clone()
                cd_c[ar, gpos] = 0.0

                # Core distances of every member, with g at its new place.
                t_new = log_terms(cd_c, self.dim)                  # (B, n): log-term to the new g
                lse = torch.logaddexp(excl[:, gpos].T, t_new)     # a != g: drop old g, add new
                lse = torch.where(torch.isnan(lse), torch.full_like(lse, -INF), lse)
                lse[ar, gpos] = torch.logsumexp(t_new, dim=1)     # g itself: its new row
                core = torch.exp(-(lse - log_n[c]) / self.dim)
                core = torch.where(torch.isfinite(lse), core, torch.zeros_like(core))

                g1 = gpos[:, None]

                def row(v, g1=g1, cd_c=cd_c, core=core):
                    v1 = v[:, None]
                    base = Dcc.index_select(0, v)                  # (B, n)
                    base.scatter_(1, g1, cd_c.gather(1, v1))       # column g: the new distances
                    base = torch.where(v1 == g1, cd_c, base)       # row g itself
                    return torch.maximum(base, torch.maximum(core.gather(1, v1), core))

                internal, sparse_c = prim(row, B, n_c, DTYPE, self.device)

                sep_c = torch.full((B,), INF, dtype=DTYPE, device=self.device)
                total = torch.zeros(B, dtype=DTYPE, device=self.device)
                for j, b, core_b, reach, sep_excl in others:
                    r = reach.expand(B, n_c).clone()
                    r[ar, gpos] = torch.maximum(cd[:, b], core_b[None, :]).min(1).values
                    dspc = torch.maximum(core, r).masked_fill(~internal, INF).min(1).values
                    sep_c = torch.minimum(sep_c, dspc)
                    total += self.n[j] * validity(torch.minimum(sep_excl, dspc), self.sparse[j])
                # Every other cluster's validity is in `total`, recomputed with its
                # separation to the moved class; noise contributes nothing.
                out[at] = (total + n_c * validity(sep_c, sparse_c)) / self.N
        return out

    # -- applying ---------------------------------------------------------------

    def replace(self, g: int, z_new, d_new: torch.Tensor | None = None) -> None:
        z_new = torch.as_tensor(z_new, dtype=DTYPE, device=self.device)
        if d_new is None:
            d_new = distances(z_new[None, :], self.Z)[0]
        d_new = d_new.to(DTYPE).clone()
        d_new[g] = 0.0
        self.D[g, :] = d_new
        self.D[:, g] = d_new
        self.Z[g] = z_new
        c = int(self.y[g])
        if c not in self.clusters:
            return
        self._class(c)
        for j in self.clusters:
            if j != c:
                self.SEP[c, j] = self.SEP[j, c] = self._sep(c, j)

    # -- checking ---------------------------------------------------------------

    def check(self, atol: float = 1e-9, *, against_reference: bool = True) -> dict:
        fresh = DBCVState(self.Z.cpu().numpy(), self.y.cpu().numpy(), self.C, device=self.device,
                          dim=self.dim, chunk=self.chunk)
        gaps = {"dbcv": abs(fresh.objective() - self.objective()),
                "dbcv_classes": float((fresh.per_class() - self.per_class()).abs().max())}
        if against_reference:
            reference, _ = dbcv_reference(self.Z.cpu().numpy(), self.y.cpu().numpy(),
                                          n_classes=self.C, dim=self.dim)
            gaps["dbcv_reference"] = abs(reference - self.objective())
        bad = {k: v for k, v in gaps.items() if not v <= atol}
        if bad:
            raise AssertionError(f"incremental DBCV state drifted: {bad}")
        return gaps


class DBCVSeeds:
    """R independent DBCV states moved in lockstep: the random baselines.

    Each step every seed replaces one point. Seeds that moved a point of the
    same class are rebuilt together -- one batched Prim's per class touched
    -- which is what makes 20 seeds cost about as much as one.
    """

    def __init__(self, base: DBCVState, R: int) -> None:
        self.base = base
        self.R = int(R)
        self.device = base.device
        self.dim = base.dim
        self.Z = base.Z.expand(self.R, -1, -1).clone()
        self.D = base.D.expand(self.R, -1, -1).clone()
        self.core = base.core.expand(self.R, -1).clone()
        self.internal = base.internal.expand(self.R, -1).clone()
        self.sparse = base.sparse.expand(self.R, -1).clone()
        self.SEP = base.SEP.expand(self.R, -1, -1).clone()

    def replace(self, gs: list[int], z_new) -> None:
        """Seed r moves point gs[r] to z_new[r]."""
        b = self.base
        z_new = torch.as_tensor(np.asarray(z_new), dtype=DTYPE, device=self.device)
        seeds = torch.arange(self.R, device=self.device)
        g = torch.as_tensor(gs, device=self.device)
        d_new = torch.cdist(z_new[:, None, :], self.Z, compute_mode="donot_use_mm_for_euclid_dist")[:, 0]
        d_new[seeds, g] = 0.0
        self.D[seeds, g, :] = d_new
        self.D[seeds, :, g] = d_new
        self.Z[seeds, g] = z_new
        classes = b.y[g].tolist()
        for c in sorted(set(classes)):
            if c not in b.clusters:
                continue
            S = torch.tensor([r for r, k in enumerate(classes) if k == c], device=self.device)
            m = b.members[c]
            Dc = self.D[S][:, m][:, :, m]
            core = core_distances(Dc, self.dim)
            internal, sparse = mst_internal(mutual_reachability(Dc, core))
            self.core[S[:, None], m[None, :]] = core
            self.internal[S[:, None], m[None, :]] = internal
            self.sparse[S, c] = sparse
            for j in b.clusters:
                if j == c:
                    continue
                mj = b.members[j]
                mr = torch.maximum(self.D[S][:, m][:, :, mj],
                                   torch.maximum(core[:, :, None], self.core[S][:, mj][:, None, :]))
                mask = internal[:, :, None] & self.internal[S][:, mj][:, None, :]
                sep = mr.masked_fill(~mask, INF).flatten(1).min(1).values
                self.SEP[S, c, j] = sep
                self.SEP[S, j, c] = sep

    def objective(self) -> torch.Tensor:
        """(R,) DBCV per seed."""
        b = self.base
        out = torch.zeros(self.R, dtype=DTYPE, device=self.device)
        if len(b.clusters) < 2:
            return out
        idx = torch.tensor(b.clusters, device=self.device)
        min_sep = self.SEP[:, idx].min(2).values               # (R, clusters)
        V = validity(min_sep, self.sparse[:, idx])
        return (V * b.n[idx]).sum(1) / b.N


# --------------------------------------------------------------------------
# a plain reference, written separately from the batched code above


def dbcv_reference(Z: np.ndarray, labels: np.ndarray, *, n_classes: int | None = None,
                   dim: int | None = None, mst: str = "prim") -> tuple[float, np.ndarray]:
    """DBCV and per-class validity, straight from the definitions, in numpy.

    `mst="scipy"` takes the tree from `scipy.sparse.csgraph` instead of the
    Prim above it, for a check that does not share the tie-breaking rule.
    """
    from scipy.special import logsumexp
    from scipy.spatial.distance import cdist

    Z = np.asarray(Z, np.float64)
    labels = np.asarray(labels)
    C = int(n_classes if n_classes is not None else labels.max() + 1)
    dim = int(dim or Z.shape[1])
    N = len(Z)
    D = cdist(Z, Z)
    core = np.zeros(N)
    internal = np.zeros(N, bool)
    sparse = np.zeros(C)
    clusters = [c for c in range(C) if (labels == c).sum() >= 2]
    for c in clusters:
        idx = np.flatnonzero(labels == c)
        n = len(idx)
        Dc = D[np.ix_(idx, idx)]
        for a in range(n):
            nz = Dc[a][Dc[a] > 0]
            core[idx[a]] = (np.exp(-(logsumexp(-dim * np.log(nz)) - np.log(n - 1)) / dim)
                            if len(nz) else 0.0)
        cc = core[idx]
        W = np.maximum(Dc, np.maximum(cc[:, None], cc[None, :]))
        edges = _prim(W) if mst == "prim" else _scipy_mst(W)
        degree = np.bincount(np.asarray([e[:2] for e in edges]).ravel(), minlength=n)
        inside = degree > 1
        internal_edges = [w for u, v, w in edges if inside[u] and inside[v]]
        sparse[c] = max(internal_edges) if internal_edges else max(w for _, _, w in edges)
        internal[idx] = inside if inside.any() else True

    SEP = np.full((C, C), np.inf)
    for a, i in enumerate(clusters):
        for j in clusters[a + 1:]:
            p = np.flatnonzero((labels == i) & internal)
            q = np.flatnonzero((labels == j) & internal)
            mr = np.maximum(D[np.ix_(p, q)], np.maximum(core[p][:, None], core[q][None, :]))
            SEP[i, j] = SEP[j, i] = mr.min()
    V = np.zeros(C)
    if len(clusters) >= 2:
        for c in clusters:
            s = SEP[c].min()
            V[c] = (s - sparse[c]) / max(s, sparse[c])
    sizes = np.bincount(labels, minlength=C)
    return float((sizes * V).sum() / N), V


def _prim(W: np.ndarray) -> list[tuple[int, int, float]]:
    n = len(W)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best = W[0].astype(np.float64).copy()
    best[0] = np.inf
    parent = np.zeros(n, int)
    edges = []
    for _ in range(n - 1):
        v = int(np.argmin(best))
        edges.append((int(parent[v]), v, float(best[v])))
        in_tree[v] = True
        closer = (W[v] < best) & ~in_tree
        best[closer] = W[v][closer]
        parent[closer] = v
        best[in_tree] = np.inf
    return edges


def _scipy_mst(W: np.ndarray) -> list[tuple[int, int, float]]:
    from scipy.sparse.csgraph import minimum_spanning_tree

    W = W.copy()
    np.fill_diagonal(W, 0.0)
    tree = minimum_spanning_tree(W).tocoo()
    return [(int(u), int(v), float(w)) for u, v, w in zip(tree.row, tree.col, tree.data)]
