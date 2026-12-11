"""Failed-seed overlap and cube start positions (no sim, no MuJoCo).

Replicates the MuJoCo env reset (see cube_start). Validated against the first-step cube position stored in demos/wbc_pinch_v3.npz (episode id = seed).
  cd src/pickplace_rl_mobile && python3 ../../scripts/seed_overlap.py
"""
import numpy as np

CLONE = [7008, 7013, 7014, 7041, 7048, 7067, 7076, 7086, 7092, 7109, 7115, 7126, 7165, 7177, 7185, 7194, 7199]  # noqa: E501
DAG = [7008, 7023, 7025, 7061, 7064, 7092, 7123, 7180]


def cube_start(seed):
    """PickPlaceEnvMuJoCo runs with enable_domain_randomization=False, so reset() takes the
    plain branch of PickPlaceEnvBase.reset: 0.6 +- 0.03 in x, 0.0 +- 0.03 in y, from default_rng(seed)."""
    rng = np.random.default_rng(seed)
    return np.array([0.6 + rng.uniform(-0.03, 0.03), 0.0 + rng.uniform(-0.03, 0.03)])


d = np.load('demos/wbc_pinch_v3.npz')
ep, obs = d['ep'], d['obs']
errs = []
for s in np.unique(ep):
    first = obs[np.where(ep == s)[0][0]]
    errs.append(np.abs(first[16:18] - cube_start(int(s))).max())
print('validation vs demo first obs (obj xy), all demo seeds: max abs diff %.4f' % max(errs))

allseeds = np.array([cube_start(s) for s in range(7000, 7200)])
print('all 200 seeds: x %.3f..%.3f mean %.3f, y %.3f..%.3f mean %.3f' % (
    allseeds[:, 0].min(), allseeds[:, 0].max(), allseeds[:, 0].mean(),
    allseeds[:, 1].min(), allseeds[:, 1].max(), allseeds[:, 1].mean()))
for name, L in (('clone failed', CLONE), ('dagger2 failed', DAG)):
    P = np.array([cube_start(s) for s in L])
    r = np.hypot(P[:, 0], P[:, 1])
    print('%s n=%d: x mean %.3f (min %.3f max %.3f) y mean %.3f, |y| mean %.3f, radius mean %.3f' % (
        name, len(L), P[:, 0].mean(), P[:, 0].min(), P[:, 0].max(), P[:, 1].mean(),
        np.abs(P[:, 1]).mean(), r.mean()))
print('all seeds |y| mean %.3f radius mean %.3f' % (
    np.abs(allseeds[:, 1]).mean(), np.hypot(allseeds[:, 0], allseeds[:, 1]).mean()))
both = sorted(set(CLONE) & set(DAG))
print('overlap', both, [tuple(np.round(cube_start(s), 3)) for s in both])
for s in DAG:
    print('dagger2 failed', s, tuple(np.round(cube_start(s), 3)))

# failure rate by cube start region (all 200 seeds 7000-7199)
seeds = list(range(7000, 7200))
P = {s: cube_start(s) for s in seeds}
region = [s for s in seeds if P[s][0] >= 0.612 and abs(P[s][1]) >= 0.018]
print('region x>=0.612 and |y|>=0.018: %d of 200 seeds' % len(region))
for name, L in (('clone', CLONE), ('dagger2', DAG)):
    inr = len([s for s in L if s in region])
    print('%s failures in region %d of %d (rate in region %.3f, outside %.3f)' % (
        name, inr, len(L), inr / len(region), (len(L) - inr) / (200 - len(region))))
