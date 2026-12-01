"""The incremental silhouette state against sklearn, on small random data."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sklearn.metrics import silhouette_samples, silhouette_score  # noqa: E402

from alertgraph.gen.silhouette import SilhouetteState, distances  # noqa: E402

# Four classes, one of them a singleton: its member scores 0, and it still
# counts as an "other class" for everyone else's b(i).
SIZES = (12, 9, 1, 14)
DIM = 6


def random_set(seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.full(n, c) for c, n in enumerate(SIZES)])
    centres = rng.normal(0, 2.0, (len(SIZES), DIM))
    Z = centres[labels] + rng.normal(0, 1.0, (len(labels), DIM))
    return Z, labels


def devices():
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    return out


@pytest.mark.parametrize("device", devices())
def test_initial_state_matches_sklearn(device):
    Z, labels = random_set()
    state = SilhouetteState(Z, labels, device=device)
    np.testing.assert_allclose(state.point_values().cpu().numpy(),
                               silhouette_samples(Z, labels), atol=1e-9)
    assert abs(state.mean() - silhouette_score(Z, labels)) < 1e-9


@pytest.mark.parametrize("device", devices())
def test_replacements_stay_exact(device):
    """30 replacements in a row, each one checked against a fresh sklearn score."""
    Z, labels = random_set(1)
    state = SilhouetteState(Z, labels, device=device)
    rng = np.random.default_rng(7)
    for _ in range(30):
        g = int(rng.integers(len(Z)))
        Z[g] = Z[g] + rng.normal(0, 1.5, DIM)
        if rng.random() < 0.5:
            state.replace(g, Z[g])  # distances computed inside
        else:
            z = torch.as_tensor(Z[g], dtype=torch.float64, device=state.device)
            state.replace(g, z, distances(z[None, :], state.Z)[0])
        assert abs(state.mean() - silhouette_score(Z, labels)) < 1e-6
        np.testing.assert_allclose(state.point_values().cpu().numpy(),
                                   silhouette_samples(Z, labels), atol=1e-6)
        gaps = state.check(atol=1e-6)
        assert gaps["D"] < 1e-9 and gaps["S"] < 1e-9


@pytest.mark.parametrize("device", devices())
def test_candidate_scores_equal_brute_force(device):
    """Every what-if score is the silhouette of that state, computed from scratch."""
    Z, labels = random_set(2)
    state = SilhouetteState(Z, labels, device=device)
    rng = np.random.default_rng(3)
    # A few candidates for every point, the singleton included.
    owner = np.repeat(np.arange(len(Z)), 3)
    cand = Z[owner] + rng.normal(0, 1.0, (len(owner), DIM))
    cand_t = torch.as_tensor(cand, dtype=torch.float64, device=state.device)
    CD = distances(cand_t, state.Z)
    valid = torch.ones(len(owner), dtype=torch.bool, device=state.device)
    valid[::5] = False
    scores = state.score_candidates(
        torch.as_tensor(owner, device=state.device), CD, valid, chunk_rows=7).cpu().numpy()
    for k, g in enumerate(owner):
        if not valid[k]:
            assert scores[k] == -np.inf
            continue
        trial = Z.copy()
        trial[g] = cand[k]
        assert abs(scores[k] - silhouette_score(trial, labels)) < 1e-9, k
    # Scoring changed nothing.
    assert abs(state.mean() - silhouette_score(Z, labels)) < 1e-9


def test_per_class_means():
    Z, labels = random_set(4)
    state = SilhouetteState(Z, labels)
    samples = silhouette_samples(Z, labels)
    expected = [samples[labels == c].mean() for c in range(len(SIZES))]
    np.testing.assert_allclose(state.per_class().numpy(), expected, atol=1e-9)
    assert state.per_class()[2] == 0.0  # the singleton


def test_check_catches_drift():
    Z, labels = random_set(5)
    state = SilhouetteState(Z, labels)
    state.S[0, 1] += 1.0
    with pytest.raises(AssertionError):
        state.check()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cpu_and_cuda_agree():
    Z, labels = random_set(6)
    cpu, gpu = SilhouetteState(Z, labels), SilhouetteState(Z, labels, device="cuda")
    owner = torch.arange(len(Z))
    cand = torch.as_tensor(Z + 0.3, dtype=torch.float64)
    a = cpu.score_candidates(owner, distances(cand, cpu.Z))
    b = gpu.score_candidates(owner.cuda(), distances(cand.cuda(), gpu.Z)).cpu()
    torch.testing.assert_close(a, b, atol=1e-9, rtol=0)


def balanced_reference(Z, labels):
    """Class-balanced silhouette from sklearn's samples: mean of class means,
    classes of one member left out."""
    samples = silhouette_samples(Z, labels)
    means = [samples[labels == c].mean() for c in np.unique(labels) if (labels == c).sum() > 1]
    return float(np.mean(means))


@pytest.mark.parametrize("device", devices())
def test_balanced_candidate_scores_equal_brute_force(device):
    Z, labels = random_set(8)
    state = SilhouetteState(Z, labels, device=device, objective="balanced")
    assert abs(state.objective() - balanced_reference(Z, labels)) < 1e-9
    assert abs(state.balanced() - balanced_reference(Z, labels)) < 1e-9
    rng = np.random.default_rng(9)
    owner = np.repeat(np.arange(len(Z)), 2)
    cand = Z[owner] + rng.normal(0, 1.0, (len(owner), DIM))
    cand_t = torch.as_tensor(cand, dtype=torch.float64, device=state.device)
    scores = state.score_candidates(
        torch.as_tensor(owner, device=state.device), distances(cand_t, state.Z), chunk_rows=5,
    ).cpu().numpy()
    for k, g in enumerate(owner):
        trial = Z.copy()
        trial[g] = cand[k]
        assert abs(scores[k] - balanced_reference(trial, labels)) < 1e-9, k


def test_balanced_objective_tracks_replacements():
    Z, labels = random_set(10)
    state = SilhouetteState(Z, labels, objective="balanced")
    rng = np.random.default_rng(11)
    for _ in range(15):
        g = int(rng.integers(len(Z)))
        Z[g] = Z[g] + rng.normal(0, 1.0, DIM)
        state.replace(g, Z[g])
        assert abs(state.objective() - balanced_reference(Z, labels)) < 1e-9
        assert abs(state.mean() - silhouette_score(Z, labels)) < 1e-9
    state.check()


def test_unknown_objective_is_refused():
    Z, labels = random_set()
    with pytest.raises(ValueError):
        SilhouetteState(Z, labels, objective="median")
