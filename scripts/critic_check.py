#!/usr/bin/env python3
"""Is a TQC critic's estimate close to the return the policy actually got? Offline, no simulator.

Loads a saved TQC model and its replay buffer, computes the discounted return that followed every
stored step (within its episode), and compares it with the critic's own estimate for that step.

    python3 scripts/critic_check.py --model rl_models/mujoco_res8/res_latest.zip \
        --buffer rl_models/mujoco_res8/res_replay.pkl

Reports counts and means, no verdict word. Only steps whose episode ends inside the buffer are
used, since the return after a step cut off by the end of the buffer is not known. Each third of
the buffer (oldest, middle, newest) is reported on its own, so a drift shows up.
"""
import argparse
import pickle

import numpy as np


def mc_returns(rewards, dones, gamma):
    """Discounted return from each step to its episode end; nan where the episode is cut off.

    rewards, dones are 1-D, in the order the steps were stored. A step with dones[i] true ends an
    episode. The tail after the last done has no known end, so its returns are nan.
    """
    n = len(rewards)
    out = np.full(n, np.nan)
    running, known = 0.0, False
    for i in range(n - 1, -1, -1):
        if dones[i]:
            running, known = 0.0, True
        running = rewards[i] + gamma * running
        out[i] = running if known else np.nan
    return out


def split_summary(q, ret):
    """Mean estimate, mean return and their gap over the steps with a known return."""
    ok = ~np.isnan(ret)
    if not ok.any():
        return dict(n=0)
    return dict(n=int(ok.sum()), q_mean=float(q[ok].mean()), return_mean=float(ret[ok].mean()),
                gap=float((q[ok] - ret[ok]).mean()),
                q_max=float(q[ok].max()), return_max=float(ret[ok].max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--model', required=True)
    ap.add_argument('--buffer', required=True)
    ap.add_argument('--max-steps', type=int, default=60000)
    args = ap.parse_args()
    import torch
    import torch._dynamo  # noqa: F401  (must precede the sb3 imports, see failure_benchmark.py)
    from sb3_contrib import TQC
    model = TQC.load(args.model, device='cpu')
    with open(args.buffer, 'rb') as f:
        buf = pickle.load(f)
    n = buf.buffer_size if buf.full else buf.pos
    n = min(n, args.max_steps)
    obs = buf.observations[:n, 0]
    act = buf.actions[:n, 0]
    rew = buf.rewards[:n, 0]
    done = buf.dones[:n, 0].astype(bool)
    ret = mc_returns(rew, done, model.gamma)
    with torch.no_grad():
        o = torch.as_tensor(obs, dtype=torch.float32)
        a = torch.as_tensor(act, dtype=torch.float32)
        quant = model.critic(o, a)  # steps x nets x quantiles
        q = quant.mean(dim=(1, 2)).numpy()
    print(f'model {args.model}  buffer steps {n}  episodes {int(done.sum())}  gamma {model.gamma}')
    for name, sl in (('oldest third', slice(0, n // 3)),
                     ('middle third', slice(n // 3, 2 * n // 3)),
                     ('newest third', slice(2 * n // 3, n)), ('all', slice(0, n))):
        s = split_summary(q[sl], ret[sl])
        print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == '__main__':
    main()
