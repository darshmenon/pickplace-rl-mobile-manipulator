"""Pure-policy gripper (action[6]) log at given seeds. Run from src/pickplace_rl_mobile:
  nice -n 19 python3 ../../scripts/grip_log.py --clone <zip> --seeds 7008,7023 --out file.json
Same loop as failure_benchmark.run (deterministic actor, no expert mixing)."""
import argparse
import functools
import json
import torch
import torch._dynamo  # noqa: F401
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from pickplace_rl_mobile.bc_finetune import PickPlaceEnvMuJoCo, _make_env, build_model, load_demos
from pickplace_rl_mobile.pickplace_env_base import add_success_rule_args

p = argparse.ArgumentParser()
p.add_argument('--clone', required=True)
p.add_argument('--stats-demos', default='demos/wbc_pinch_v3.npz')
p.add_argument('--seeds', required=True)
add_success_rule_args(p)
p.add_argument('--out', required=True)
a = p.parse_args()
seeds = [int(s) for s in a.seeds.split(',')]
make_one = functools.partial(_make_env, a.cube_success, False)
venv = VecNormalize(make_vec_env(make_one, n_envs=1, vec_env_cls=DummyVecEnv),
                    norm_obs=True, norm_reward=False, clip_obs=10.0)
m = build_model(venv, load_demos(a.stats_demos))
m.set_parameters(a.clone)
actor = m.policy.actor.eval()
env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0, ee_site='pinch',
                         cube_success=a.cube_success)
res = {}
for s in seeds:
    obs, _ = env.reset(seed=s)
    done, n, info, log = False, 0, {}, []
    while not done and n < 400:
        o = venv.normalize_obs(obs[None]).astype(np.float32)
        with torch.no_grad():
            act = actor(torch.as_tensor(o), deterministic=True).numpy()[0]
        log.append((n, int(obs[33]), float(obs[12]), float(act[6])))
        obs, _, term, trunc, info = env.step(np.clip(act, -1, 1))
        done, n = term or trunc, n + 1
    L = np.array(log)
    out = dict(ok=bool(info.get('is_success')), max_phase=int(info.get('max_phase', 0)), steps=n)
    for ph in (1, 2, 3, 4):
        x = L[L[:, 1] == ph]
        if len(x):
            g = x[:, 3]
            out[f'phase{ph}'] = dict(n=len(x), near_zero_frac=float((np.abs(g) < 0.2).mean()),
                                     sign_flips=int((np.diff(np.sign(g)) != 0).sum()),
                                     pos_frac=float((g > 0).mean()), finger_max=float(x[:, 2].max()))
    out['trace_phase2'] = [(int(r[0]), round(r[2], 3), round(r[3], 3)) for r in L[L[:, 1] == 2][-40:]]
    res[s] = out
json.dump(res, open(a.out, 'w'), indent=1)
print({s: (r['ok'], r['max_phase']) for s, r in res.items()})
