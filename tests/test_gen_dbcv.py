"""DBCV: the batched incremental state against a plain reference."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from alertgraph.gen.dbcv import (  # noqa: E402
    DBCVState,
    core_distances,
    dbcv_reference,
    mst_internal,
)
from alertgraph.gen.silhouette import distances  # noqa: E402

# A singleton (noise), a pair (no internal node), a triple and three larger
# classes: every special case the definitions have.
SIZES = (14, 1, 2, 3, 11, 9)
DIM = 6


def random_set(seed: int = 0, spread: float = 1.0):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.full(n, c) for c, n in enumerate(SIZES)])
    centres = rng.normal(0, 3.0, (len(SIZES), DIM))
    return centres[labels] + rng.normal(0, spread, (len(labels), DIM)), labels


def devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def test_core_distance_matches_the_formula():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(7, DIM))
    D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    expected = [(np.sum(D[a][D[a] > 0] ** -DIM) / 6) ** (-1 / DIM) for a in range(7)]
    got = core_distances(torch.as_tensor(D), DIM).numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_core_distance_survives_a_high_dimension():
    """d^-128 overflows float64 for d < 0.004; the log-space form does not."""
    D = torch.tensor([[0.0, 1e-3, 2e-3], [1e-3, 0.0, 5.0], [2e-3, 5.0, 0.0]], dtype=torch.float64)
    core = core_distances(D, 128)
    assert torch.isfinite(core).all() and (core > 0).all()
    assert core[0] < 1e-3 * 1.01  # dominated by the nearest neighbour


def test_prim_and_scipy_trees_agree_without_ties():
    """On raw distances the MST is unique, and both find it."""
    from alertgraph.gen.dbcv import _prim, _scipy_mst

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(15, DIM))
    W = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    edges = lambda tree: sorted(tuple(sorted(e[:2])) for e in tree)  # noqa: E731
    assert edges(_prim(W)) == edges(_scipy_mst(W))


def test_mutual_reachability_ties_make_the_tree_matter():
    """Under mutual reachability both trees weigh the same but need not have
    the same internal nodes, so DBCV is pinned to one tie-breaking rule."""
    from alertgraph.gen.dbcv import _prim, _scipy_mst

    Z, labels = random_set(1)
    idx = np.flatnonzero(labels == 0)
    D = np.sqrt(((Z[idx][:, None] - Z[idx][None]) ** 2).sum(-1))
    core = core_distances(torch.as_tensor(D), DIM).numpy()
    W = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    assert sum(w for *_, w in _prim(W)) == pytest.approx(sum(w for *_, w in _scipy_mst(W)))


def test_batched_prim_matches_the_reference_tree():
    from alertgraph.gen.dbcv import _prim

    rng = np.random.default_rng(2)
    W = rng.random((3, 9, 9))
    W = (W + W.transpose(0, 2, 1)) / 2
    internal, sparse = mst_internal(torch.as_tensor(W))
    for b in range(3):
        edges = _prim(W[b])
        degree = np.bincount(np.asarray([e[:2] for e in edges]).ravel(), minlength=9)
        inside = degree > 1
        np.testing.assert_array_equal(internal[b].numpy(), inside)
        weights = [w for u, v, w in edges if inside[u] and inside[v]]
        assert float(sparse[b]) == pytest.approx(max(weights))


@pytest.mark.parametrize("device", devices())
def test_state_matches_reference(device):
    Z, labels = random_set(3)
    state = DBCVState(Z, labels, device=device)
    expected, per_class = dbcv_reference(Z, labels)
    assert state.objective() == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(state.per_class().cpu().numpy(), per_class, atol=1e-12)
    assert per_class[1] == 0.0  # the singleton is noise


@pytest.mark.parametrize("device", devices())
def test_candidate_scores_equal_brute_force(device):
    Z, labels = random_set(4)
    state = DBCVState(Z, labels, device=device, chunk=4)
    rng = np.random.default_rng(5)
    owner = np.repeat(np.arange(len(Z)), 2)
    cand = Z[owner] + rng.normal(0, 1.2, (len(owner), DIM))
    cand_t = torch.as_tensor(cand, dtype=torch.float64, device=state.device)
    valid = torch.ones(len(owner), dtype=torch.bool, device=state.device)
    valid[3] = False
    scores = state.score_candidates(torch.as_tensor(owner, device=state.device),
                                    distances(cand_t, state.Z), valid).cpu().numpy()
    for k, g in enumerate(owner):
        if not valid[k]:
            assert scores[k] == -np.inf
            continue
        trial = Z.copy()
        trial[g] = cand[k]
        assert scores[k] == pytest.approx(dbcv_reference(trial, labels)[0], abs=1e-10), k
    assert state.objective() == pytest.approx(dbcv_reference(Z, labels)[0], abs=1e-12)


@pytest.mark.parametrize("device", devices())
def test_replacements_stay_exact(device):
    Z, labels = random_set(6)
    state = DBCVState(Z, labels, device=device)
    rng = np.random.default_rng(7)
    for _ in range(25):
        g = int(rng.integers(len(Z)))
        Z[g] = Z[g] + rng.normal(0, 1.0, DIM)
        state.replace(g, Z[g])
        assert state.objective() == pytest.approx(dbcv_reference(Z, labels)[0], abs=1e-10)
    gaps = state.check()
    assert gaps["dbcv"] < 1e-10 and gaps["dbcv_reference"] < 1e-10


def test_separated_classes_score_high_and_shuffled_ones_low():
    Z, labels = random_set(8, spread=0.2)
    tight = dbcv_reference(Z, labels)[0]
    shuffled = dbcv_reference(Z, np.random.default_rng(9).permutation(labels))[0]
    assert tight > 0.5
    assert shuffled < tight - 0.5
    assert -1.0 <= shuffled <= 1.0


def test_check_catches_drift():
    Z, labels = random_set(10)
    state = DBCVState(Z, labels)
    state.sparse[0] += 1.0
    with pytest.raises(AssertionError):
        state.check()


def test_leave_one_out_lse_matches_direct():
    from alertgraph.gen.dbcv import leave_one_out_lse, log_terms

    rng = np.random.default_rng(11)
    Z = rng.normal(size=(8, DIM))
    D = torch.as_tensor(np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)))
    T = log_terms(D, DIM)
    got = leave_one_out_lse(T)
    for a in range(8):
        for g in range(8):
            keep = [b for b in range(8) if b != g]
            assert float(got[a, g]) == pytest.approx(float(torch.logsumexp(T[a, keep], 0)), abs=1e-12)


@pytest.mark.parametrize("device", devices())
def test_seed_batch_matches_independent_states(device):
    from alertgraph.gen.dbcv import DBCVSeeds

    Z, labels = random_set(12)
    R = 4
    seeds = DBCVSeeds(DBCVState(Z, labels, device=device), R)
    own = [Z.copy() for _ in range(R)]
    rng = np.random.default_rng(13)
    for _ in range(12):
        gs = rng.integers(len(Z), size=R).tolist()
        z = np.stack([own[r][g] + rng.normal(0, 1.0, DIM) for r, g in enumerate(gs)])
        for r, g in enumerate(gs):
            own[r][g] = z[r]
        seeds.replace(gs, z)
        got = seeds.objective().cpu().numpy()
        for r in range(R):
            assert got[r] == pytest.approx(dbcv_reference(own[r], labels)[0], abs=1e-10)
