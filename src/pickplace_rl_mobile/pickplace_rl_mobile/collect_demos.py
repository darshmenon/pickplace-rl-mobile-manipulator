#!/usr/bin/env python3
"""
Record expert demonstrations from the whole-body controller (wbc_baseline.py)
on the MuJoCo pick-place env, for behavior-cloning / demo-seeded RL.

The controller acts through the env's normal 9-D action, so every recorded
(obs, action) pair is something a policy can reproduce exactly. Exploration
noise is added to the *executed* action (DART-style) to widen state coverage,
while the *clean* expert action is stored as the BC label. Only successful
episodes are kept.

  python3 -m pickplace_rl_mobile.collect_demos --episodes 160 --workers 16 \
      --out demos/wbc_pinch.npz

--pad-friction-range LOW HIGH draws one gripper pad friction scale per episode (log-uniform),
so a clone sees more than the nominal pads. Off by default.

--dart-from FILE replaces the isotropic noise by noise shaped like a learner's error (DART, see
dart_noise.py), with the same total variance. Off by default; not run in the sim yet.
"""

import argparse
import contextlib
import multiprocessing as mp
import os

import numpy as np

from pickplace_rl_mobile.dart_noise import make_dart_noise
from pickplace_rl_mobile.pickplace_env_base import add_success_rule_args

_FIELDS = ('obs', 'act_clean', 'act_exec', 'rew', 'next_obs', 'done', 'ep')


def pad_scale(seed, scale_range):
    """Pad friction scale of one episode, log-uniform in scale_range; 1.0 without a range.

    Its generator is separate from the action noise one, so the noise of a seed does not change.
    """
    if scale_range is None:
        return 1.0
    low, high = scale_range
    if not 0.0 < low <= high < np.inf:
        raise ValueError(f'pad friction range needs 0 < LOW <= HIGH, got {low} {high}')
    u = np.random.default_rng([int(seed), 1]).uniform(np.log(low), np.log(high))
    return float(np.clip(np.exp(u), low, high))


def _collect(args):
    seeds, noise, cube_success, scale_range, domain_rand, dart_from = args
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
    from pickplace_rl_mobile.robustness_sweep import scaled
    from pickplace_rl_mobile.wbc_baseline import WholeBodyController

    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True,
                             curriculum_stage=0, ee_site='pinch',
                             cube_success=cube_success,
                             enable_domain_randomization=domain_rand)
    ctrl = WholeBodyController(env, ee_site='pinch')
    out = {k: [] for k in _FIELDS}
    kept = tried = 0
    scales = []  # pad friction of the kept episodes
    for seed in seeds:
        rng = np.random.default_rng(seed)
        dart = make_dart_noise(dart_from, noise, seed) if dart_from else None
        obs, _ = env.reset(seed=int(seed))
        ctrl.reset()
        ep = {k: [] for k in _FIELDS}
        done = False
        scale = pad_scale(seed, scale_range)
        with (contextlib.nullcontext() if scale_range is None
              else scaled(env, 'pad_friction', scale)):
            while not done:
                clean = ctrl.act()
                execd = clean.copy()
                # noise on arm + base only; the gripper command stays decisive
                if dart is None:
                    execd[:6] += rng.normal(0, noise, 6)
                    execd[7:] += rng.normal(0, 5 * noise, 2)
                else:
                    execd += dart.sample()
                execd = np.clip(execd, -1, 1).astype(np.float32)
                nxt, r, term, trunc, info = env.step(execd)
                ep['obs'].append(obs)
                ep['act_clean'].append(clean)
                ep['act_exec'].append(execd)
                ep['rew'].append(r)
                ep['next_obs'].append(nxt)
                ep['done'].append(float(term))
                ep['ep'].append(int(seed))
                obs = nxt
                done = term or trunc
        tried += 1
        if info.get('is_success'):
            kept += 1
            scales.append(scale)
            for k in _FIELDS:
                out[k].extend(ep[k])
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}, kept, tried, scales


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=160)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--noise', type=float, default=0.02,
                   help='std of action noise on executed arm actions (base gets 5x)')
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--out', default='demos/wbc_pinch.npz')
    add_success_rule_args(p)
    p.add_argument('--pad-friction-range', type=float, nargs=2, metavar=('LOW', 'HIGH'),
                   default=None, help='scale the pad friction per episode (default off)')
    p.add_argument('--domain-rand', action='store_true',
                   help='randomise friction, mass and start pose in the env (as bc_finetune does)')
    p.add_argument('--dart-from', default=None, metavar='FILE',
                   help='.npy covariance or .npz (expert, learner actions) to shape the noise')
    args = p.parse_args()
    if args.dart_from:
        make_dart_noise(args.dart_from, args.noise, 0)  # refuse a bad file before workers
    pad_scale(args.seed, args.pad_friction_range)  # refuse a bad range before starting workers

    seeds = np.arange(args.seed, args.seed + args.episodes)
    parts = np.array_split(seeds, args.workers)
    chunks = [(c, args.noise, args.cube_success, args.pad_friction_range, args.domain_rand,
              args.dart_from)
              for c in parts if len(c)]
    with mp.get_context('spawn').Pool(len(chunks)) as pool:
        results = pool.map(_collect, chunks)

    data = {k: np.concatenate([r[0][k] for r in results]) for k in _FIELDS}
    kept = sum(r[1] for r in results)
    tried = sum(r[2] for r in results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)
    if args.pad_friction_range:
        used = [s for r in results for s in r[3]]
        if used:
            print(f'pad friction scale of kept episodes: min {min(used):.2f}, median '
                  f'{np.median(used):.2f}, max {max(used):.2f}, above 1.5: '
                  f'{sum(s > 1.5 for s in used)}')
    print(f'kept {kept}/{tried} successful episodes, {len(data["obs"])} transitions -> {args.out}')


if __name__ == '__main__':
    main()
