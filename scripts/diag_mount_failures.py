"""Per-seed failure diagnosis of the WBC at the current ARM_MOUNT_Z: furthest stage,
closest pinch-to-cube distance, and which body the arm touches (platform/chassis)."""
import os, sys, numpy as np, mujoco
from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
from pickplace_rl_mobile.wbc_baseline import WholeBodyController
env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0, ee_site='pinch', cube_success=True); m, d = env.model, env.data
ctrl = WholeBodyController(env, ee_site='pinch', grasp_tol=float(os.environ.get('GRASP_TOL', 0.02)))
pin = m.site('gripper_pinch').id
arm_bodies = {i for i in range(m.nbody) if m.body(i).name.endswith('_link') or m.body(i).name.startswith('gripper')}
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    env.reset(seed=seed); ctrl.reset()
    best = 9.0; stages = []; touch = {}; done = False; steps = 0; info = {}
    while not done and steps < 3000:
        _, r, te, tr, info = env.step(ctrl.act()); steps += 1; done = te or tr
        o = env.real_object_pos
        best = min(best, float(np.linalg.norm(d.site_xpos[pin] - o)))
        if not stages or stages[-1] != ctrl.stage: stages.append(ctrl.stage)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for a, b in ((b1, b2), (b2, b1)):
                if a in arm_bodies and m.body(b).name in ('world', 'chassis'):
                    k = m.body(a).name + '-' + m.body(b).name
                    touch[k] = touch.get(k, 0) + 1
    print(f"seed {seed} ok={bool(info.get('is_success'))} max_phase={info.get('max_phase')} stages={'>'.join(stages)} "
          f"min_pinch_cube={best:.3f} touches={touch}", flush=True)
