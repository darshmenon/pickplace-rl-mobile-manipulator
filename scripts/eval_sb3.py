#!/usr/bin/env python3
"""Score a model saved by train_mujoco on fixed seeds, the way the clone and DAgger were scored.

Default task (full pick and place, curriculum stage 0), whole body, pinch site, the environment's
success flag, deterministic policy, max 400 steps. One CSV row per seed (seed, success, max_phase,
steps) so two policies can be paired by seed.

    python3 scripts/eval_sb3.py --algo ppo --model DIR/ppo_model.zip \
        --vecnorm DIR/ppo_vecnormalize.pkl \
        --seed-start 8000 --seeds 400 --out ppo.csv
"""
import argparse
import csv


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--algo', choices=['tqc', 'sac', 'ppo'], required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--vecnorm', required=True)
    ap.add_argument('--seed-start', type=int, default=8000)
    ap.add_argument('--seeds', type=int, default=400)
    ap.add_argument('--max-steps', type=int, default=400)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import torch  # noqa: F401
    import torch._dynamo  # noqa: F401  (must precede the sb3 imports, see failure_benchmark.py)
    import numpy as np
    from sb3_contrib import TQC
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo

    def make():
        return PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                                  ee_site='pinch')
    venv = VecNormalize.load(args.vecnorm, DummyVecEnv([make]))
    venv.training, venv.norm_reward = False, False
    model = {'tqc': TQC, 'sac': SAC, 'ppo': PPO}[args.algo].load(args.model, device='cpu')
    env = make()
    rows = []
    for s in range(args.seed_start, args.seed_start + args.seeds):
        obs, _ = env.reset(seed=s)
        done, n, info = False, 0, {}
        while not done and n < args.max_steps:
            act, _ = model.predict(venv.normalize_obs(obs[None]).astype(np.float32),
                                   deterministic=True)
            obs, _, term, trunc, info = env.step(act[0])
            done, n = term or trunc, n + 1
        rows.append(dict(seed=s, success=int(bool(info.get('is_success'))),
                         max_phase=int(info.get('max_phase', 0)), steps=n))
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'success', 'max_phase', 'steps'])
        w.writeheader()
        w.writerows(rows)
    ok = sum(r['success'] for r in rows)
    print(f'{args.algo}: {ok} of {len(rows)} succeeded (environment flag), seeds '
          f'{args.seed_start} to {args.seed_start + len(rows) - 1}')


if __name__ == '__main__':
    main()
