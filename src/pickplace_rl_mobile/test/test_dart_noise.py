import numpy as np
import pytest

from pickplace_rl_mobile.dart_noise import (
    ARM_BASE_MASK, DartNoise, fit_covariance, match_total_variance)


def test_fit_recovers_error_covariance():
    rng = np.random.default_rng(0)
    expert = rng.uniform(-1, 1, (20000, 3))
    true = np.array([[0.04, 0.01, 0], [0.01, 0.09, 0], [0, 0, 0.01]])
    learner = expert + rng.multivariate_normal(np.zeros(3), true, 20000)
    assert np.allclose(fit_covariance(expert, learner), true, atol=5e-3)


def test_fit_rejects_bad_shapes():
    with pytest.raises(ValueError):
        fit_covariance(np.zeros((5, 3)), np.zeros((5, 2)))
    with pytest.raises(ValueError):
        fit_covariance(np.zeros((1, 3)), np.zeros((1, 3)))


def test_sample_follows_covariance_and_mask():
    cov = np.diag([0.04, 0.01, 0.09, 0.0, 0.0, 0.0, 0.5, 0.02, 0.02]) + 1e-9 * np.eye(9)
    n = DartNoise(cov, scale=1.0, mask=ARM_BASE_MASK, seed=1)
    s = np.array([n.sample() for _ in range(20000)])
    assert np.all(s[:, 6] == 0)
    assert abs(s[:, 0].std() - 0.2) < 0.01 and abs(s[:, 2].std() - 0.3) < 0.01


def test_same_seed_same_noise_and_scale():
    cov = np.eye(4) * 0.01
    a = DartNoise(cov, seed=3).sample()
    assert np.allclose(a, DartNoise(cov, seed=3).sample())
    assert np.allclose(2 * a, DartNoise(cov, scale=2.0, seed=3).sample())


def test_match_total_variance():
    cov = np.diag([0.04, 0.09])
    k = match_total_variance(cov, 0.26)
    assert abs(np.trace(k * k * cov) - 0.26) < 1e-12
    with pytest.raises(ValueError):
        match_total_variance(cov, 0)


def test_mask_length_checked():
    with pytest.raises(ValueError):
        DartNoise(np.eye(3), mask=[True, False])


def test_make_dart_noise_matches_isotropic_budget(tmp_path):
    from pickplace_rl_mobile.dart_noise import isotropic_trace, make_dart_noise
    cov = np.diag([0.04, 0.01, 0.09, 0.02, 0.02, 0.01, 0.5, 0.02, 0.05])
    f = tmp_path / 'cov.npy'
    np.save(f, cov)
    n = make_dart_noise(str(f), 0.02, seed=3)
    s = np.array([n.sample() for _ in range(40000)])
    assert np.all(s[:, 6] == 0)
    assert abs((s ** 2).sum(axis=1).mean() - isotropic_trace(0.02)) < 0.05 * isotropic_trace(0.02)


def test_make_dart_noise_from_pairs_and_bad_size(tmp_path):
    from pickplace_rl_mobile.dart_noise import make_dart_noise
    rng = np.random.default_rng(0)
    e = rng.uniform(-1, 1, (500, 9))
    f = tmp_path / 'pairs.npz'
    np.savez(f, expert=e, learner=e + rng.normal(0, 0.1, e.shape))
    assert make_dart_noise(str(f), 0.02, seed=0).sample().shape == (9,)
    np.save(tmp_path / 'bad.npy', np.eye(4))
    with pytest.raises(ValueError):
        make_dart_noise(str(tmp_path / 'bad.npy'), 0.02, seed=0)
