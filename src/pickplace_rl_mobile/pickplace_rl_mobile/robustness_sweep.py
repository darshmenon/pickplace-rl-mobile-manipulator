#!/usr/bin/env python3
"""Two MuJoCo sweeps that say what the pick policy is sensitive to.

offset       How far off the nominal pick pose may the base stop? Shifts the base by 0 to 20 cm
(forward,
             sideways) and 0 to 20 deg (yaw) after reset, then runs the pick. Tells you the goal
             tolerance Nav2 has to meet, and whether the policy needs randomized base starts.
noise        Gaussian noise on the cube position the policy sees, physics unchanged.
sensitivity  One parameter at a time (pad friction, cube friction, cube mass, gripper effort)
             scaled away from nominal, success rate logged per scale. Shows which range is worth
             randomizing.
             Cube friction only changes contact with the platform: the pads have contact priority.
             Wheel friction is not swept: the MuJoCo wheels have no contacts, the base is driven
             by planar joints.

  python3 -m pickplace_rl_mobile.robustness_sweep offset --seeds 10 --out docs/base_offset_sweep.md
  python3 -m pickplace_rl_mobile.robustness_sweep sensitivity --seeds 10
  python3 -m pickplace_rl_mobile.robustness_sweep offset --clone rl_models/mujoco_ft_v3/tqc_bc.zip

Cube-judged success is the default; --soft-success keeps the legacy gripper metric.
Policy is the whole-body controller unless --clone is given (then the cloned actor).
"""

import argparse
import contextlib
import csv

import numpy as np

from pickplace_rl_mobile.pickplace_env_base import add_success_rule_args
from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo

OFFSETS_M = (0.02, 0.05, 0.10, 0.20)
OFFSETS_DEG = (2.0, 5.0, 10.0, 20.0)
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
NOISE_M = (0.0, 0.005, 0.01, 0.02)


def make_env(cube_success=True):
    return PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                              ee_site='pinch', cube_success=cube_success)


def shift_base(env, dx=0.0, dy=0.0, dyaw=0.0):
    """Move the base from its reset pose. dx, dy are in the world frame of the reset pose (yaw 0)."""  # noqa: E501
    import mujoco
    d = env.data
    d.qpos[env._base_x_qpos] += dx
    d.qpos[env._base_y_qpos] += dy
    d.qpos[env._base_yaw_qpos] += dyaw
    mujoco.mj_forward(env.model, d)
    env._pull_state()


@contextlib.contextmanager
def scaled(env, name, scale):
    """Temporarily scale one physical parameter; restores it on exit."""
    m = env.model
    if name == 'cube_friction':
        gid = m.body('pickup_object').geomadr[0]
        old = m.geom_friction[gid].copy()
        m.geom_friction[gid] = old * np.array([scale, 1.0, 1.0])
        restore = lambda: m.geom_friction.__setitem__(gid, old)  # noqa: E731
    elif name == 'pad_friction':
        # the pads have contact priority, so theirs is the friction the grasp really uses
        gids = [g for g in range(m.ngeom) if '_pad' in m.geom(g).name]
        if not gids:
            raise ValueError('no gripper pad geoms in the model')
        old = m.geom_friction[gids].copy()
        m.geom_friction[gids] = old * np.array([scale, 1.0, 1.0])
        restore = lambda: m.geom_friction.__setitem__(gids, old)  # noqa: E731
    elif name == 'cube_mass':
        bid = m.body('pickup_object').id
        old = float(m.body_mass[bid])
        m.body_mass[bid] = old * scale
        restore = lambda: m.body_mass.__setitem__(bid, old)  # noqa: E731
    elif name == 'gripper_effort':
        aid = env._gripper_act_adr
        gain, bias, frc = m.actuator_gainprm[aid].copy(
        ), m.actuator_biasprm[aid].copy(), m.actuator_forcerange[aid].copy()
        m.actuator_gainprm[aid, 0] = gain[0] * scale
        m.actuator_biasprm[aid, 1] = bias[1] * scale
        m.actuator_forcerange[aid] = frc * scale

        def restore():
            m.actuator_gainprm[aid], m.actuator_biasprm[aid], m.actuator_forcerange[aid] = gain, bias, frc  # noqa: E501
    else:
        raise ValueError(name)
    try:
        yield
    finally:
        restore()


def make_policy(env, clone_path, stats_demos):
    """Returns (reset(), act()) callables bound to env."""
    if clone_path is None:
        from pickplace_rl_mobile.wbc_baseline import WholeBodyController
        ctrl = WholeBodyController(env, ee_site='pinch')
        return ctrl.reset, ctrl.act
    import torch
    import torch._dynamo  # noqa: F401  (must precede sb3 imports)
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from pickplace_rl_mobile.bc_finetune import _make_env, build_model, load_demos
    venv = VecNormalize(make_vec_env(_make_env, n_envs=1, vec_env_cls=DummyVecEnv),
                        norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = build_model(venv, load_demos(stats_demos))
    model.set_parameters(clone_path)
    actor = model.policy.actor.eval()

    def act():
        o = venv.normalize_obs(env.get_observation()[None]).astype(np.float32)
        with torch.no_grad():
            return np.clip(actor(torch.as_tensor(o), deterministic=True).numpy()[0], -1.0, 1.0)
    return (lambda: None), act


def noisy_cube(env, policy, std, seed):
    """The same policy seeing the cube position with Gaussian noise; the physics is untouched."""
    reset, act = policy
    rng = np.random.default_rng(seed)

    def noisy_act():
        true = env.real_object_pos
        env.real_object_pos = true + rng.normal(0.0, std, 3)
        try:
            return act()
        finally:
            env.real_object_pos = true
    return reset, noisy_act


def run_episode(env, policy, seed, perturb=None, max_steps=400, log=None):
    reset, act = policy
    env.reset(seed=seed)
    if perturb:
        perturb(env)
    reset()
    done, n, info = False, 0, {}
    top = base_x = -np.inf
    while not done and n < max_steps:
        _, _, term, trunc, info = env.step(act())
        done, n = term or trunc, n + 1
        top = max(top, float(env.real_object_pos[2]))
        base_x = max(base_x, float(env.base_pose[0]))
    ok = bool(info.get('is_success'))
    if log is not None:  # where the cube really ended, whatever the success flag says
        cube = env.real_object_pos
        log.append(dict(seed=seed, success=int(ok), steps=n, phase=info.get('max_phase'),
                        end_x=round(float(cube[0]), 4), end_y=round(float(cube[1]), 4),
                        end_z=round(float(cube[2]), 4),
                        xy_err=round(float(np.linalg.norm((cube - env.target_pos)[:2])), 4),
                        max_cube_z=round(top, 4), max_base_x=round(base_x, 4)))
    return ok


def success_rate(env, policy, seeds, perturb=None, log=None):
    return float(np.mean([run_episode(env, policy, s, perturb, log=log) for s in seeds]))


def offset_sweep(env, policy, seeds):
    rows = [('nominal', 0.0, success_rate(env, policy, seeds))]
    axes = [('forward (m)', lambda v: dict(dx=v), OFFSETS_M),
            ('sideways (m)', lambda v: dict(dy=v), OFFSETS_M),
            ('yaw (deg)', lambda v: dict(dyaw=np.deg2rad(v)), OFFSETS_DEG)]
    for label, kw, values in axes:
        for v in values:
            for sign in (1, -1):
                sr = success_rate(env, policy, seeds, lambda e: shift_base(e, **kw(sign * v)))
                rows.append((label, sign * v, sr))
                print(f'{label:13s} {sign * v:+7.2f}  success={sr:.2f}', flush=True)
    return rows


def sensitivity_sweep(env, policy, seeds, log=None):
    rows = []
    for name in ('pad_friction', 'cube_friction', 'cube_mass', 'gripper_effort'):
        for sc in SCALES:
            start = 0 if log is None else len(log)
            with scaled(env, name, sc):
                sr = success_rate(env, policy, seeds, log=log)
            for entry in ([] if log is None else log[start:]):
                entry.update(parameter=name, value=sc)
            rows.append((name, sc, sr))
            print(f'{name:15s} x{sc:<5} success={sr:.2f}', flush=True)
    return rows


def noise_sweep(env, policy, seeds, log=None):
    rows = []
    for std in NOISE_M:
        start = 0 if log is None else len(log)
        sr = float(np.mean([run_episode(env, noisy_cube(env, policy, std, s), s, log=log)
                            for s in seeds]))
        for entry in ([] if log is None else log[start:]):
            entry.update(parameter='cube_pos_noise_m', value=std)
        rows.append(('cube_pos_noise_m', std, sr))
        print(f'cube_pos_noise  {std:<6} success={sr:.2f}', flush=True)
    return rows


def to_markdown(title, header, rows, n_seeds, who):
    lines = [f'# {title}', '', f'Policy: {who}, {n_seeds} seeds per row.', '',
             f'| {header[0]} | {header[1]} | Success |', '|---|---|---|']
    lines += [f'| {a} | {b:+.2f} | {c:.2f} |' if header[1].startswith('Offset') else f'| {a} | {"x" if header[1] == "Scale" else ""}{b} | {c:.2f} |'  # noqa: E501
              for a, b, c in rows]
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['offset', 'sensitivity', 'noise'])
    add_success_rule_args(p)
    p.add_argument('--per-seed', default=None,
                   help='sensitivity and noise: write one CSV row per episode')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--seed-start', type=int, default=5000)
    p.add_argument('--clone', default=None,
                   help='cloned TQC zip; default is the whole-body controller')
    p.add_argument('--stats-demos', default='demos/wbc_pinch_v3.npz')
    p.add_argument('--out', default=None, help='write the table to this markdown file')
    args = p.parse_args()
    env = make_env(args.cube_success)
    policy = make_policy(env, args.clone, args.stats_demos)
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    who = 'clone' if args.clone else 'whole-body controller'
    log = [] if args.per_seed else None
    if args.cube_success:
        who += ' (cube-judged success, target on the platform)'
    else:
        who += ' (soft success, gripper after lift)'
    if args.mode == 'noise':
        text = to_markdown('Cube position noise', ('Parameter', 'Std (m)'),
                           noise_sweep(env, policy, seeds, log), args.seeds, who)
    elif args.mode == 'offset':
        text = to_markdown('Base offset sweep', ('Axis', 'Offset'),
                           offset_sweep(env, policy, seeds), args.seeds, who)
    else:
        text = to_markdown('Parameter sensitivity', ('Parameter', 'Scale'), sensitivity_sweep(env, policy, seeds, log),  # noqa: E501
                           args.seeds, who)
    print('\n' + text)
    if log:
        with open(args.per_seed, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(log)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
