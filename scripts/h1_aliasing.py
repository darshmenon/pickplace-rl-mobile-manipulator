"""H1 test, offline: do near-identical observations get different WBC labels?
Obs normalised exactly as in training (demo mean/std of demos/wbc_pinch_v3.npz, var + 1e-6,
clip 10). For each step, find neighbours from OTHER episodes within an L2 radius r in the 46-dim
normalised space (k=15 nearest). Conflict = arm label max abs diff over dims 0-5 above ARM_TOL, or
gripper (dim 6) sign differs. Reported per phase, for the latch band (phase 2, controlled point
xy error to cube 0.012-0.03 m) and for the whole file.
  cd src/pickplace_rl_mobile && nice -n 19 python3 ../../scripts/h1_aliasing.py"""
import sys
import numpy as np
from scipy.spatial import cKDTree

ARM_TOL = 0.3
FILES = sys.argv[1:] or ['demos/wbc_pinch_v3.npz', 'rl_models/mujoco_dag2/demos_dagger.npz',
                         'demos/wbc_pinch.npz']
ref = np.load('demos/wbc_pinch_v3.npz')['obs']
mu, sd = ref.mean(0), np.sqrt(ref.var(0) + 1e-6)


def run(path, radii=(0.5, 1.0)):
    d = np.load(path)
    obs, lab, ep = d['obs'], d['act_clean'], d['ep']
    z = np.clip((obs - mu) / sd, -10, 10).astype(np.float32)
    ph = obs[:, 33].astype(int)
    xy = np.hypot(obs[:, 19], obs[:, 20])
    zerr = np.abs(obs[:, 21])
    tree = cKDTree(z)
    dist, idx = tree.query(z, k=16, workers=1)
    print('\n==', path, 'steps', len(obs), 'episodes', len(np.unique(ep)))
    for r in radii:
        # neighbours from other episodes within r
        near = (dist[:, 1:] <= r) & (ep[idx[:, 1:]] != ep[:, None])
        has = near.any(1)
        arm_d = np.abs(lab[idx[:, 1:], :6] - lab[:, None, :6]).max(2)
        g_d = np.sign(lab[idx[:, 1:], 6]) != np.sign(lab[:, None, 6])
        conf_arm = (near & (arm_d > ARM_TOL)).any(1)
        conf_g = (near & g_d).any(1)
        print(' radius %.1f' % r)
        groups = [('phase %d' % p, ph == p) for p in (1, 2, 3, 4)]
        groups.append(('phase2 latch band xy 0.012-0.03', (ph == 2) & (xy >= 0.012) & (xy <= 0.03)))
        groups.append(('phase2 band, z err > 0.04', (ph == 2) & (xy >= 0.012) & (xy <= 0.03) & (zerr > 0.04)))  # noqa: E501
        for name, m in groups:
            n = int(m.sum())
            if n == 0:
                continue
            h = int((has & m).sum())
            print('  %-34s n=%6d with other-episode neighbour %5.1f%%  | of those: arm conflict %5.1f%%  gripper conflict %5.1f%%' % (  # noqa: E501
                name, n, 100 * h / n, 100 * (conf_arm & m).sum() / max(h, 1),
                100 * (conf_g & m).sum() / max(h, 1)))


for f in FILES:
    run(f)
