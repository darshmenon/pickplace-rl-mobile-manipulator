#!/usr/bin/env python3
"""Headless smoke check of the MuJoCo pick-and-place env. One process, no display, no GPU.

    PYTHONPATH=src/pickplace_rl_mobile python3 scripts/headless_check.py --seeds 10 \
        --out check.json

Four checks, each reported as a count and never a verdict word:
  finite       observations and rewards stay finite (controller rollouts and random actions)
  determinism  the same seed twice gives the same observations and rewards
  randomised   with domain randomisation on, which physics arrays of the model change on reset
               (friction, body mass, gravity); an array that never changes means the setting
               does nothing, which is how a randomisation can silently do nothing for months
  end reason   per episode: terminated or truncated, success, steps, and a success with no
               release (a success reported for a cube that was never let go)
Exit 0 when the report was written, 1 when a finite or determinism check failed.
"""
import argparse
import json
import sys

import numpy as np


def all_finite(*arrays):
    """True when every value in every array is finite."""
    return all(bool(np.all(np.isfinite(np.asarray(a, dtype=float)))) for a in arrays)


def same_rollout(a, b):
    """True when two rollouts (lists of (obs, reward)) match exactly."""
    if len(a) != len(b):
        return False
    return all(np.array_equal(oa, ob) and ra == rb for (oa, ra), (ob, rb) in zip(a, b))


def changed_arrays(before, after):
    """Names of the arrays that differ between two {name: array} snapshots."""
    return sorted(k for k in before if not np.array_equal(before[k], after[k]))


def snapshot(model):
    """The physics arrays a randomisation could touch."""
    return {'geom_friction': model.geom_friction.copy(), 'body_mass': model.body_mass.copy(),
            'gravity': np.array(model.opt.gravity), 'geom_size': model.geom_size.copy()}


def rollout(env, act, seed, max_steps):
    """Run one episode; returns the (obs, reward) list and a summary."""
    obs, _ = env.reset(seed=int(seed))
    traj, info, done, n = [(obs.copy(), 0.0)], {}, False, 0
    term = trunc = False
    while not done and n < max_steps:
        obs, rew, term, trunc, info = env.step(act(obs))
        traj.append((obs.copy(), float(rew)))
        done, n = term or trunc, n + 1
    return traj, dict(seed=int(seed), steps=n, terminated=bool(term), truncated=bool(trunc),
                      success=bool(info.get('is_success')),
                      released=getattr(env, '_release_steps', None) is not None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--first-seed', type=int, default=4000)
    p.add_argument('--max-steps', type=int, default=400)
    p.add_argument('--out')
    args = p.parse_args(argv)
    import contextlib
    import io
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
    from pickplace_rl_mobile.wbc_baseline import WholeBodyController

    def quiet(fn, *a):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a)

    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site='pinch', cube_success=True)
    ctrl = WholeBodyController(env, ee_site='pinch')
    seeds = range(args.first_seed, args.first_seed + args.seeds)

    def wbc(_obs):
        return np.clip(ctrl.act(), -1, 1)

    report = {'episodes': [], 'non_finite_steps': 0}
    first = None
    for s in seeds:
        ctrl.reset()
        traj, summ = quiet(rollout, env, wbc, s, args.max_steps)
        bad = sum(0 if all_finite(o, r) else 1 for o, r in traj)
        summ['non_finite_steps'] = bad
        summ['success_without_release'] = bool(summ['success'] and not summ['released'])
        report['episodes'].append(summ)
        report['non_finite_steps'] += bad
        first = first or traj
    rng = np.random.default_rng(0)
    rand_bad = 0
    for s in list(seeds)[:3]:
        traj, _ = quiet(rollout, env, lambda _o: rng.uniform(-1, 1, 9).astype(np.float32), s, 100)
        rand_bad += sum(0 if all_finite(o, r) else 1 for o, r in traj)
    report['non_finite_steps_random_actions'] = rand_bad
    ctrl.reset()
    again, _ = quiet(rollout, env, wbc, seeds[0], args.max_steps)
    report['deterministic_same_seed'] = same_rollout(first, again)
    # randomisation reaching the model
    renv = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                              ee_site='pinch', enable_domain_randomization=True)
    base = snapshot(renv.model)
    changed = set()
    for s in range(5):
        quiet(renv.reset, s)
        changed |= set(changed_arrays(base, snapshot(renv.model)))
    report['randomisation_changed_model_arrays'] = sorted(changed)
    report['randomiser_config'] = {k: str(v) for k, v in vars(renv.randomizer.config).items()
                                   if 'friction' in k or 'mass' in k or 'gravity' in k}
    ends = report['episodes']
    report['summary'] = dict(
        episodes=len(ends), succeeded=sum(e['success'] for e in ends),
        terminated=sum(e['terminated'] for e in ends), truncated=sum(e['truncated'] for e in ends),
        success_without_release=sum(e['success_without_release'] for e in ends))
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    ok = (report['non_finite_steps'] == 0 and rand_bad == 0 and report['deterministic_same_seed'])
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
