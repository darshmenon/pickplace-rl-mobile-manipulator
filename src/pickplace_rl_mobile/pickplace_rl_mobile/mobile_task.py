#!/usr/bin/env python3
"""
Mobile pick-and-place in MuJoCo: a cube the base has to drive to, and a bin to put it in.

The platform, cube and bin are shifted `distance` metres along x, so the robot starts that much
farther away. Two cameras are added for later vision work: `base_cam` on the chassis and
`wrist_cam` on the gripper. The existing env, controller and default task are not changed.

Chain: optional drive-up skill, controller picks and places, gripper lifts clear, then
the bin placement is judged from the true cube pose only. The drive-up skill is unstable here
(the arm's reaction pushes the base off line), so the default lets the controller's own base
motion do it.

  python3 -m pickplace_rl_mobile.mobile_task --check reach --distance 0.5 --episodes 5
"""

import argparse
import contextlib
import io
import json

import mujoco
import numpy as np

from pickplace_rl_mobile import pickplace_env_mujoco as pm
from pickplace_rl_mobile.grasp_check import cube_lifted, is_held, tilt_deg
from pickplace_rl_mobile.pickplace_env_base import PLATFORM_TARGET_POS
from pickplace_rl_mobile.wbc_baseline import WholeBodyController, _DOWN

CUBE_X = 0.6                  # cube start x at distance 0, as in the default task
CUBE_X_JITTER = 0.08
CUBE_Y_RANGE = (-0.08, 0.03)  # stays 0.15 m or more from the bin centre
PLATFORM_HALF_Y = 0.30        # wider than the default 0.25 so the bin fits
BIN_HALF = 0.08               # inner half width of the bin
BIN_WALL = 0.005              # half thickness of a wall
BIN_HEIGHT = 0.03
REST_Z = 0.1325
CMD_MOVE = 0.005              # m/s of commanded base speed that counts as asked to move
NO_MOVE_STEP = 0.0005         # m of base travel in one step that counts as not moving
STANDOFF = CUBE_X             # the drive skill stops this far short of the cube along x
IMAGE_SIZE = 96


def render_rgbd(model, data, camera, width=IMAGE_SIZE, height=IMAGE_SIZE):
    """RGB uint8 (H,W,3) and depth float32 metres (H,W) from a named MuJoCo camera."""
    rgb_r = mujoco.Renderer(model, height, width)
    rgb_r.update_scene(data, camera=camera)
    rgb = rgb_r.render().copy()
    rgb_r.close()
    depth_r = mujoco.Renderer(model, height, width)
    depth_r.enable_depth_rendering()
    depth_r.update_scene(data, camera=camera)
    depth = depth_r.render().copy()
    depth_r.close()
    return rgb, depth


def _look_at_quat(pos, target, up):
    """Camera orientation (MuJoCo cameras look along -z, with y up)."""
    back = np.asarray(pos, dtype=float) - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    mat = np.column_stack([right, np.cross(back, right), back])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat


def build_model(distance=0.0, with_bin=False):
    scene = pm._build_scene_spec()
    platform = scene.geom('platform')
    platform.pos = [CUBE_X + distance, 0.0, platform.pos[2]]
    platform.size = [platform.size[0], PLATFORM_HALF_Y, platform.size[2]]
    if with_bin:
        bx, by = PLATFORM_TARGET_POS[0] + distance, PLATFORM_TARGET_POS[1]
        z = pm._PLATFORM_TOP + BIN_HEIGHT / 2
        outer = BIN_HALF + 2 * BIN_WALL
        for i, (dx, dy, sx, sy) in enumerate((
                (BIN_HALF + BIN_WALL, 0, BIN_WALL, outer),
                (-BIN_HALF - BIN_WALL, 0, BIN_WALL, outer),
                (0, BIN_HALF + BIN_WALL, outer, BIN_WALL),
                (0, -BIN_HALF - BIN_WALL, outer, BIN_WALL))):
            scene.worldbody.add_geom(
                name=f'bin_wall_{i}', type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[bx + dx, by + dy, z], size=[sx, sy, BIN_HEIGHT / 2],
                rgba=[0.15, 0.3, 0.8, 1])
    ur3 = mujoco.MjSpec.from_file(f'{pm._ASSETS_DIR}/ur3/ur3.xml')
    gripper = mujoco.MjSpec.from_file(f'{pm._ASSETS_DIR}/robotiq_2f85/2f85.xml')
    ur3.attach(gripper, prefix='gripper_', site=ur3.site('attachment_site'))
    scene.attach(ur3, prefix='', site=scene.site('arm_attach'))
    eye = np.array([-0.05, 0.0, 0.60])   # chassis frame
    scene.body('chassis').add_camera(
        name='base_cam', pos=eye, fovy=60,
        quat=_look_at_quat(eye, np.array([0.60, 0.08, 0.0]), [0, 0, 1]))
    eye = np.array([0.10, 0.0, 0.01])    # gripper base frame, tool axis +z
    scene.body('gripper_base').add_camera(
        name='wrist_cam', pos=eye, fovy=75,
        quat=_look_at_quat(eye, np.array([0.0, 0.0, 0.17]), [1, 0, 0]))
    return scene.compile()


class MobilePickEnv(pm.PickPlaceEnvMuJoCo):
    """Cube-judged env with the workstation `distance` metres farther along x."""

    def __init__(self, distance=0.0, with_bin=False, target_z=None, max_obj_dist=None, **kwargs):
        self.distance = float(distance)
        if max_obj_dist is not None:
            self.max_obj_dist = float(max_obj_dist)  # default keeps the env's 1.5 m cap
        self.target_z = target_z  # release height of the cube centre; None keeps the default
        self._rng = None
        original = pm._build_model
        pm._build_model = lambda **_: build_model(self.distance, with_bin)
        try:
            super().__init__(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site='pinch', cube_success=True, **kwargs)
        finally:
            pm._build_model = original

    def reset(self, seed=None, **kwargs):
        self._rng = np.random.default_rng([0 if seed is None else int(seed), 2])
        return super().reset(seed=seed, **kwargs)

    def _spawn_object(self, x, y, z):
        if self._rng is not None:  # once per reset: place the cube and move the goal
            x = CUBE_X + self.distance + self._rng.uniform(-CUBE_X_JITTER, CUBE_X_JITTER)
            y = self._rng.uniform(*CUBE_Y_RANGE)
            self._rng = None
            self.object_start_pos[:2] = x, y
            self.object_pos[:2] = x, y
            self.target_pos = np.array(PLATFORM_TARGET_POS, dtype=np.float32)
            self.target_pos[0] += self.distance
            if self.target_z is not None:
                self.target_pos[2] = self.target_z
            marker = self.model.geom('target_marker').id
            self.model.geom_pos[marker] = [*self.target_pos[:2], pm._PLATFORM_TOP + 0.001]
        super()._spawn_object(x, y, z)


def in_bin(cube_pos, bin_xy, cube_half=pm._OBJECT_HALF_SIZE):
    """The cube lies flat on the bin floor, wholly inside the walls."""
    off = np.abs(np.asarray(cube_pos[:2], dtype=float) - bin_xy)
    return bool(np.all(off <= BIN_HALF - cube_half + 1e-9)
                and abs(cube_pos[2] - REST_Z) <= 0.004)


cube_tilt_deg = tilt_deg


def drive_command(base_pose, goal_x):
    """(linear m/s, angular rad/s, arrived) to roll along y = 0 up to goal_x and stop there."""
    x, y, yaw = base_pose
    left = goal_x - x
    if left <= 0.01:
        return 0.0, 0.0, True
    # slow enough to stop in the remaining distance with the base's 0.08 m/s^2
    linear = min(0.25, float(np.sqrt(2 * 0.06 * left)))
    heading = float(np.clip(-1.5 * y, -0.3, 0.3))
    return linear, float(np.clip(1.5 * (heading - yaw), -0.5, 0.5)), False


def _step(env, action):
    with contextlib.redirect_stdout(io.StringIO()):  # the env prints approach diagnostics
        return env.step(action)


def run_episode(env, ctrl, seed, drive=True, max_steps=500, retract_steps=15,
                settle_steps=10, on_step=None):
    """One chain: drive, pick and place, lift clear, judge. Returns what really happened."""
    env.reset(seed=seed)
    ctrl.reset()
    env.max_episode_steps = max_steps + retract_steps + settle_steps
    start = env.real_object_pos.copy()
    rec = dict(seed=int(seed), distance=env.distance, arrived=not drive, picked=False,
               released=False, env_success=False, steps=0, drive_steps=0,
               cmd_no_move_steps=0)
    base_path = [env.base_pose[:2].copy()]
    info, done = {}, False
    last_cube = [env.real_object_pos.copy(), 0.0]  # cube position and its movement in one step

    def advance(action):
        out = _step(env, action)
        rec['steps'] += 1
        base_path.append(env.base_pose[:2].copy())
        # the base was commanded to roll but did not move: a stall the controller cannot see
        if abs(env._cmd_linear) > CMD_MOVE and (
                np.linalg.norm(base_path[-1] - base_path[-2]) < NO_MOVE_STEP):
            rec['cmd_no_move_steps'] += 1
        cube = env.real_object_pos
        last_cube[1] = float(np.linalg.norm(cube - last_cube[0]))
        last_cube[0] = cube.copy()
        pinch = env.data.site_xpos[ctrl.pinch_id]
        # picked by the true poses: cube up and between the fingers
        if cube_lifted(cube[2], start[2]) and is_held(
                env.joint_positions[6], cube, pinch, 0.10, 0.70, xy_tol=0.05, z_tol=0.05):
            rec['picked'] = True
        if on_step:
            on_step(env)
        return out

    if drive:
        # the reset pose rests the gripper on the platform edge: raise the arm before rolling
        while rec['steps'] < max_steps and ctrl.stage == 'raise':
            a = ctrl.act()
            a[7:] = 0.0
            advance(a)
        goal = start[0] - STANDOFF
        while rec['steps'] < max_steps and not rec['arrived']:
            linear, angular, rec['arrived'] = drive_command(env.base_pose, goal)
            a = ctrl._to_action(np.zeros(8), -1.0, 1)  # holds the arm up against gravity
            a[7], a[8] = linear / 0.5, angular / 1.0
            advance(a)
        for _ in range(5 if rec['arrived'] else 0):  # let the base roll to a stop
            advance(ctrl._to_action(np.zeros(8), -1.0, 1))
        rec['drive_steps'] = rec['steps']
    while rec['steps'] < max_steps and not done:
        _, _, term, trunc, info = advance(ctrl.act())
        done = term or trunc
    rec['env_success'] = bool(info.get('is_success'))
    # what the env judge saw when it decided: steps since release, how fast the cube still moved,
    # how tilted it was (the later in_bin is read after the retract and settle steps)
    rec['judge_steps_after_release'] = (None if env._release_steps is None
                                        else int(env._release_steps))
    rec['judge_cube_speed'] = round(last_cube[1], 5)
    rec['judge_tilt_deg'] = round(cube_tilt_deg(env.data.xmat[env._object_body_id]), 1)
    rec['released'] = env._release_steps is not None
    rec['max_phase'] = int(env.max_phase_reached)
    # lift the gripper straight up with the base still, then let the cube settle
    goal = env.data.site_xpos[ctrl.pinch_id] + np.array([0.0, 0.0, 0.10])
    for i in range(retract_steps + settle_steps):
        a = np.zeros(9, dtype=np.float32)
        if i < retract_steps and rec['released']:
            qd = ctrl._solve(goal - env.data.site_xpos[ctrl.pinch_id], _DOWN,
                             posture_gain=0.0, base_locked=True)
            a = ctrl._to_action(qd, -1.0, 5)
            a[7:] = 0.0
        a[6] = -1.0 if rec['released'] else (1.0 if rec['picked'] else -1.0)
        advance(a)
    cube = env.real_object_pos
    rec['in_bin'] = rec['released'] and in_bin(cube, env.target_pos[:2])
    rec['cube_end'] = [round(float(v), 4) for v in cube]
    rec['cube_tilt_deg'] = round(cube_tilt_deg(
        env.data.xmat[env._object_body_id]), 1)
    rec['target_err'] = round(float(np.linalg.norm(cube[:2] - env.target_pos[:2])), 4)
    rec['base_travel'] = round(float(
        np.linalg.norm(np.diff(np.array(base_path), axis=0), axis=1).sum()), 3)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', choices=['reach', 'level1'], required=True,
                   help='reach: controller alone, no bin; level1: drive skill and bin')
    p.add_argument('--distance', type=float, nargs='+', required=True,
                   help='workstation offsets in metres, used in turn over the seeds')
    p.add_argument('--drive', choices=['none', 'skill'], default='none',
                   help='skill: separate drive-up skill first (unstable, see mobile_task notes)')
    p.add_argument('--target-z', type=float, default=None,
                   help='release height of the cube centre in metres (default 0.15)')
    p.add_argument('--yaw-pull', type=float, default=0.0,
                   help='null-space pull of the base yaw toward zero (default off)')
    p.add_argument('--base-weight', type=float, default=2.0,
                   help='penalty on base motion (default 2.0, lower moves the base more)')
    p.add_argument('--max-obj-dist', type=float, default=None,
                   help='episode ends beyond this base to cube distance in metres (default 1.5)')
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', help='append one JSON line per episode')
    args = p.parse_args()
    level1 = args.check == 'level1'
    envs = {}
    for i in range(args.episodes):
        distance = args.distance[i % len(args.distance)]
        if distance not in envs:
            env = MobilePickEnv(distance, with_bin=level1, target_z=args.target_z,
                                max_obj_dist=args.max_obj_dist)
            envs[distance] = (env, WholeBodyController(env, ee_site='pinch',
                                                       yaw_pull=args.yaw_pull,
                                                       base_weight=args.base_weight))
        rec = run_episode(*envs[distance], args.seed + i, drive=args.drive == 'skill',
                          max_steps=600)
        line = json.dumps({'check': args.check, **rec})
        print(line, flush=True)
        if args.out:
            with open(args.out, 'a') as f:
                f.write(line + '\n')


if __name__ == '__main__':
    main()
