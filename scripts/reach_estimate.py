"""Tool-down reachability of the pinch site, from the MuJoCo UR3 model (kinematics only, no
stepping, no sim). For each (x, y) cube position at the grasp height it runs multi-start
damped least squares IK for the arm joints with the base fixed at the reset pose, asks for the
pinch site at the cube centre (and at the 0.06 m hover height) with the site z axis pointing
down (within TILT_DEG), and joint limits +-2pi (elbow +-pi) like the env. Output: reachable
fraction per x and the x range per y. Uses the MuJoCo model, so the mount height and tool
length are the MuJoCo ones; the Gazebo URDF may differ (check before trusting a margin).
  cd src/pickplace_rl_mobile && nice -n 19 python3 ../../scripts/reach_estimate.py"""
import numpy as np
import mujoco
from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo

TILT_DEG = 10.0
POS_TOL = 0.003
CUBE_Z = 0.1325
HOVER = 0.06
LOW = np.array([-2 * np.pi] * 6)
HIGH = np.array([2 * np.pi] * 6)
LOW[2], HIGH[2] = -np.pi, np.pi

env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                         ee_site='pinch')
env.reset(seed=0)
m, d = env.model, env.data
site = m.site('gripper_pinch').id
qadr = np.asarray(env._arm_qpos_adr)
vadr = np.asarray(env._arm_qvel_adr)
q_home = d.qpos[qadr].copy()
rng = np.random.default_rng(0)
jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def solve(target, starts=14, iters=150):
    for k in range(starts):
        q = q_home.copy() if k == 0 else rng.uniform(LOW * 0.5, HIGH * 0.5)
        for _ in range(iters):
            d.qpos[qadr] = q
            mujoco.mj_forward(m, d)
            pos = d.site_xpos[site]
            axis = d.site_xmat[site].reshape(3, 3)[:, 2]
            e_p = target - pos
            e_a = np.array([0, 0, -1.0]) - axis
            tilt = np.degrees(np.arccos(np.clip(axis @ np.array([0, 0, -1.0]), -1, 1)))
            if np.linalg.norm(e_p) < POS_TOL and tilt < TILT_DEG:
                return True
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack([jp[:, vadr], 0.3 * (-skew(axis) @ jr[:, vadr])])
            e = np.concatenate([e_p, 0.3 * e_a])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + 0.7 * dq, LOW, HIGH)
    return False


xs = np.round(np.arange(0.30, 0.701, 0.025), 3)
ys = [-0.15, -0.10, -0.03, 0.0, 0.03, 0.10, 0.15]
base = d.site_xpos[m.site('gripper_pinch').id].copy()
print('pinch site at home pose (world):', np.round(base, 3))
sh = d.xpos[m.body('shoulder_link').id]
print('MuJoCo shoulder_link body (world): %s; Gazebo URDF shoulder is at spawn x + 0, so Gazebo world x = MuJoCo world x - %.3f' % (np.round(sh, 3), sh[0]))
for label, dz in (('cube centre z=%.4f' % CUBE_Z, 0.0), ('hover z=%.4f' % (CUBE_Z + HOVER), HOVER)):
    print('\n' + label + ' (1 = tool-down pose found, 0 = not found in 14 starts)')
    print('   x:  ' + ' '.join('%5.3f' % x for x in xs))
    for y in ys:
        row = [int(solve(np.array([x, y, CUBE_Z + dz]))) for x in xs]
        reach = [x for x, r in zip(xs, row) if r]
        print('y=%+5.2f ' % y + ' '.join('  %d  ' % r for r in row) +
              ('   reachable x %.3f..%.3f' % (min(reach), max(reach)) if reach else '   none'))
