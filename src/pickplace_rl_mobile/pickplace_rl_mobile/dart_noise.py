"""DART noise fitted to a learner (Laskey et al. 2017), without touching the sim.

collect_demos adds the same isotropic noise everywhere. DART instead shapes the noise like
the learner's own mistakes: take the gap between a trained policy's action and the
controller's action on the same states, use its covariance, and rescale so the expected
squared size matches a target. Rolling the controller with that noise visits states the
policy tends to reach, and the clean controller action stays the label.

  cov = fit_covariance(expert_actions, learner_actions)
  noise = DartNoise(cov, scale=1.0, mask=ARM_BASE_MASK, seed=seed)
  execd = clip(clean + noise.sample())

collect_demos --dart-from FILE uses it: FILE is a (9, 9) .npy covariance, or an .npz holding
`expert` and `learner` action arrays of shape (n, 9) logged from a trained policy.
"""
import numpy as np

# arm (0..5) and base (7, 8) get noise; the gripper command (6) stays decisive
ARM_BASE_MASK = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1], dtype=bool)


def fit_covariance(expert, learner, ridge=1e-6):
    """Covariance of (learner - expert) actions, shape (d, d), with a small ridge."""
    expert = np.asarray(expert, dtype=np.float64)
    learner = np.asarray(learner, dtype=np.float64)
    if expert.shape != learner.shape or expert.ndim != 2 or len(expert) < 2:
        raise ValueError('expected two arrays of shape (n, d) with n >= 2')
    err = learner - expert
    cov = np.cov(err, rowvar=False)
    return np.atleast_2d(cov) + ridge * np.eye(err.shape[1])


class DartNoise:
    """Gaussian noise with a fitted covariance, scaled and masked to some dimensions."""

    def __init__(self, cov, scale=1.0, mask=None, seed=0):
        cov = np.asarray(cov, dtype=np.float64)
        d = cov.shape[0]
        self.mask = np.ones(d, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if self.mask.shape != (d,):
            raise ValueError('mask length must match the covariance size')
        sub = cov[np.ix_(self.mask, self.mask)]
        self.chol = np.linalg.cholesky(sub) * float(scale)
        self.d = d
        self.rng = np.random.default_rng(seed)

    def sample(self):
        out = np.zeros(self.d)
        out[self.mask] = self.chol @ self.rng.standard_normal(self.chol.shape[0])
        return out


def match_total_variance(cov, target_trace):
    """Scale factor (for DartNoise scale=) so trace(scale^2 * cov) equals target_trace.

    Use it to give DART the same total noise budget as the fixed isotropic noise it replaces.
    """
    tr = float(np.trace(cov))
    if tr <= 0 or target_trace <= 0:
        raise ValueError('trace and target must be positive')
    return float(np.sqrt(target_trace / tr))


def isotropic_trace(noise):
    """Total variance of the fixed noise in collect_demos: arm 6 dims at noise, base 2 at 5x."""
    return 6 * noise ** 2 + 2 * (5 * noise) ** 2


def load_cov(path):
    """Covariance from a .npy matrix or from an .npz with `expert` and `learner` arrays."""
    if str(path).endswith('.npz'):
        z = np.load(path)
        return fit_covariance(z['expert'], z['learner'])
    cov = np.asarray(np.load(path), dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError('covariance file must hold a square matrix')
    return cov


def make_dart_noise(path, noise, seed, mask=ARM_BASE_MASK):
    """DartNoise from a file, scaled so its total variance equals the isotropic budget."""
    cov = load_cov(path)
    if cov.shape[0] != len(mask):
        raise ValueError('covariance size %d does not match the action size %d'
                         % (cov.shape[0], len(mask)))
    masked = np.zeros_like(cov)
    masked[np.ix_(mask, mask)] = cov[np.ix_(mask, mask)]
    scale = match_total_variance(masked, isotropic_trace(noise))
    return DartNoise(cov, scale=scale, mask=mask, seed=seed)
