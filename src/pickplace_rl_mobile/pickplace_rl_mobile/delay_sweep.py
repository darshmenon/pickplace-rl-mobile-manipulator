"""Success of the whole-body controller when its actions arrive late.

Each action is applied `delay` control steps after the controller chose it; until the first one
arrives the robot gets zero arm and base commands with the gripper open. The cube is judged by
its true pose, not the environment's flag. The number it gives is success against delay, which
says whether an asynchronous policy node with a deadline watchdog would matter here.

    python3 -m pickplace_rl_mobile.delay_sweep --delays 0 1 2 5 --episodes 20 --seed 3000 \
        --out f.jsonl
"""
import argparse
import collections
import json

import numpy as np

REST_TOL = 0.004   # cube centre within this of its start height counts as flat
TARGET_TOL = 0.05  # and within this horizontal distance of the target


class DelayLine:
    """First in, first out line that returns each pushed action `delay` pushes later."""

    def __init__(self, delay, idle):
        if delay < 0:
            raise ValueError('delay must be 0 or more')
        self.buf = collections.deque([np.array(idle, dtype=np.float32)] * int(delay))

    def __call__(self, action):
        self.buf.append(np.asarray(action, dtype=np.float32))
        return self.buf.popleft()


def true_pose_ok(cube, start, target):
    """Cube flat at its start height and over the target, from the true pose alone."""
    cube, start, target = (np.asarray(v, dtype=float) for v in (cube, start, target))
    return bool(abs(cube[2] - start[2]) <= REST_TOL
                and np.linalg.norm(cube[:2] - target[:2]) <= TARGET_TOL)


def run(delay, seeds, max_steps=400):
    """One record per seed at the given delay."""
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
    from pickplace_rl_mobile.wbc_baseline import WholeBodyController
    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site='pinch', cube_success=True)
    ctrl = WholeBodyController(env, ee_site='pinch')
    idle = np.zeros(9, dtype=np.float32)
    idle[6] = -1.0  # gripper open
    rows = []
    for seed in seeds:
        env.reset(seed=int(seed))
        ctrl.reset()
        line = DelayLine(delay, idle)
        start = env.real_object_pos.copy()
        info, n, done = {}, 0, False
        while not done and n < max_steps:
            _, _, term, trunc, info = env.step(np.clip(line(ctrl.act()), -1, 1))
            done, n = term or trunc, n + 1
        rows.append(dict(delay=int(delay), seed=int(seed), steps=n,
                         env_success=bool(info.get('is_success')),
                         true_ok=true_pose_ok(env.real_object_pos, start, env.target_pos)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--delays', type=int, nargs='+', default=[0, 1, 2, 5])
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed', type=int, default=3000)
    p.add_argument('--out')
    args = p.parse_args()
    seeds = range(args.seed, args.seed + args.episodes)
    for d in args.delays:
        rows = run(d, seeds)
        for r in rows:
            print(json.dumps(r), flush=True)
            if args.out:
                with open(args.out, 'a') as f:
                    f.write(json.dumps(r) + '\n')
        print(f'delay {d}: true pose {sum(r["true_ok"] for r in rows)}/{len(rows)}, '
              f'env flag {sum(r["env_success"] for r in rows)}/{len(rows)}', flush=True)


if __name__ == '__main__':
    main()
