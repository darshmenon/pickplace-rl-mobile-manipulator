"""Carry a glass from the kitchen counter to the table without tipping it.

The Gazebo room is one 5 m by 4 m living room with a doorway and no second room, and the
tall side table is above the UR3's reach. This module is the runnable version of that task
in MuJoCo:

  room pick    cube on the bin, place beside it, with the walls in the way of nothing
  doorway      pick the cube, drive out through the doorway, come back, then place
  glass        drive out to a counter, pick up a glass, carry it back to the low table,
               and fail if the glass stays tipped (liquid is not simulated)

The glass is not carried by the whole-body controller. That controller swings the arm at
the far target and opens the gripper a few centimetres high, so here it only picks. The
arm is then pulled in, the base drives, and the glass is lowered until it rests.

A stage fails if the arm or chassis touches a wall. `--record DIR` saves one video per stage.

The low table is the bin height. The 0.75 m side table in the room stays as furniture.
"""

import contextlib
import math
import os

import numpy as np

# Doorway in the back wall, matching worlds/pickplace_world_room.world (0.8 m gap).
DOOR_X = -1.5
DOOR_HALF = 0.4
# Same standoff as the working bin pick: base at x=0.16, cube at x=0.60.
KITCHEN_XY = (-2.45, 0.0)
PARK_XY = (-2.01, 0.0)
PARK_YAW = math.pi
PLACE_XY = (0.6, 0.18)
GLASS_RADIUS = 0.032
GLASS_HALF_H = 0.05
GLASS_Z = 0.10 + GLASS_HALF_H
GLASS_GRASP_Z = 0.025  # grip above the centre so the glass swings less in the pads
SPILL_DEG = 20.0
# Distance from base centre to the pinch point: stretched to set down, pulled in to drive.
REACH = 0.44
TUCK_REACH = 0.24
CARRY_Z = 0.30
GLASS_TUCK_VMAX = 0.3  # joint speed cap while the glass is tucked in, rad/s

# MuJoCo box sizes are half-extents. Full sizes match the room SDF.
ROOM_WALLS = (
    ('wall_front', (3.5, 0.0, 1.2), (0.05, 2.05, 1.2)),
    ('wall_left', (1.0, 2.05, 1.2), (2.55, 0.05, 1.2)),
    ('wall_right', (1.0, -2.05, 1.2), (2.55, 0.05, 1.2)),
    ('wall_back_a', (-1.5, 1.225, 1.2), (0.05, 0.825, 1.2)),
    ('wall_back_b', (-1.5, -1.225, 1.2), (0.05, 0.825, 1.2)),
    ('door_lintel', (-1.5, 0.0, 2.15), (0.05, 0.45, 0.25)),
)
ROOM_FURNITURE = (
    ('side_table', (1.4, -1.3, 0.375), (0.4, 0.25, 0.375)),
    ('shelf', (3.2, 1.2, 0.6), (0.175, 0.6, 0.6)),
    ('sofa', (0.5, 1.6, 0.25), (0.7, 0.3, 0.25)),
)


def wrap_angle(angle):
    """Wrap an angle in radians to (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def base_command(x, y, yaw, goal_xy, goal_yaw=None, cruise=0.2, tol=0.05, yaw_tol=0.12):
    """(linear, angular) to drive the heading toward goal_xy, then match goal_yaw.

    Turns in place while the heading error is large, so the base goes through the
    doorway instead of sliding sideways. Returns (0, 0) once it is there.
    """
    dx, dy = goal_xy[0] - x, goal_xy[1] - y
    dist = math.hypot(dx, dy)
    face = math.atan2(dy, dx) if dist > tol else yaw
    if goal_yaw is not None and dist <= tol:
        face = goal_yaw
    err = wrap_angle(face - yaw)
    if dist <= tol and abs(err) <= yaw_tol:
        return 0.0, 0.0
    ang = float(np.clip(1.5 * err, -0.8, 0.8))
    if abs(err) > 0.45 or dist <= tol:
        return 0.0, ang
    return float(min(cruise, max(0.06, dist))), ang


def doorway_clear(y, half_width=0.175):
    """True if a chassis of this half-width fits the 0.8 m doorway at this y."""
    return abs(y) + half_width < DOOR_HALF


class SpillWatch:
    """A carried glass has spilled once it stays tipped for a few control ticks."""

    def __init__(self, limit=SPILL_DEG, ticks=3):
        self.limit = limit
        self.need = ticks
        self.n = 0
        self.peak = 0.0

    def step(self, tilt, lifted):
        if not lifted:
            self.n = 0
            return False
        self.peak = max(self.peak, float(tilt))
        self.n = self.n + 1 if tilt > self.limit else 0
        return self.n >= self.need


class CarryRoute:
    """Waypoints the base must reach, in order, before the place is allowed.

    The last waypoint is the place. Earlier ones (the far side of the doorway) are
    driven to while the gripper stays closed.
    """

    def __init__(self, waypoints, arrive=0.25):
        self.waypoints = [tuple(w) for w in waypoints]
        self.arrive = arrive
        self.i = 0
        self.went_out = False
        self.came_back = False
        self.door_y = 0.0

    def update(self, xy):
        x, y = float(xy[0]), float(xy[1])
        if x < DOOR_X - 0.2:
            self.went_out = True
        # placing parks the base near x = 0.16, so the threshold sits just inside the door
        if self.went_out and x > DOOR_X + 0.5:
            self.came_back = True
        if abs(x - DOOR_X) < 0.3:
            self.door_y = max(self.door_y, abs(y))
        goal = self.waypoints[self.i]
        dist = math.hypot(x - goal[0], y - goal[1])
        if self.i < len(self.waypoints) - 1 and dist < self.arrive:
            self.i += 1
        return self.i == len(self.waypoints) - 1

    @property
    def goal(self):
        return self.waypoints[self.i]


def _stage_env(room, kind, arm_visuals=False):
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
    from pickplace_rl_mobile.wbc_baseline import WholeBodyController

    env = PickPlaceEnvMuJoCo(
        enable_assist=False, whole_body=True, curriculum_stage=0,
        ee_site='pinch', cube_success=True, room=room, object_kind=kind,
        arm_visuals=arm_visuals)
    return env, WholeBodyController(env, ee_site='pinch')


def drive_base(env, route, goal_xy, goal_yaw, max_steps=800):
    """Drive with the arm parked. True once the base has held the goal for a few ticks."""
    still = 0
    for _ in range(max_steps):
        route.update(env.base_pose[:2])
        lin, ang = base_command(
            env.base_pose[0], env.base_pose[1], env.base_pose[2], goal_xy, goal_yaw)
        env._drive_base(lin, ang)
        env._advance_physics(0.2)
        if lin == 0.0 and ang == 0.0:
            still += 1
            if still >= 5:
                _stop_base(env)
                return True
        else:
            still = 0
    _stop_base(env)
    return False


def _stop_base(env):
    """Drop the commanded base speed. The accel ramp would otherwise keep coasting."""
    env._target_linear = 0.0
    env._target_angular = 0.0
    env._cmd_linear = 0.0
    env._cmd_angular = 0.0
    env.data.qvel[env._base_x_qvel] = 0.0
    env.data.qvel[env._base_y_qvel] = 0.0
    env.data.qvel[env._base_yaw_qvel] = 0.0
    env._advance_physics(0.05)


def wall_hits(env):
    """Names of the walls the robot is touching right now."""
    import mujoco

    walls = {name for name, _, _ in ROOM_WALLS}
    hits = set()
    for contact in env.data.contact:
        names = {mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                 for g in (contact.geom1, contact.geom2)}
        if 'object_geom' not in names:
            hits |= names & walls
    return hits


class Recorder:
    """Save each stage as an HD mp4 from a fixed wide room angle.

    The camera sits above the side-table corner and looks across the bin toward
    the doorway, so the walls, furniture, kitchen counter and robot all stay in
    one frame. Lookat only drifts a little toward the base. That framing is what
    later clips and blog stills need. Default is 1280x720; pass hd=1080 for
    1920x1080.
    """

    # lookat stays inside the 5 x 4 m room; a camera outside only sees the wall faces
    _ROOM = np.array([0.6, 0.0, 0.25])

    def __init__(self, env, path, fps=12, hd=720):
        import imageio.v2 as imageio
        import mujoco

        self.env = env
        if hd >= 1080:
            width, height = 1920, 1080
            distance = 4.2
        else:
            width, height = 1280, 720
            distance = 3.8
        env.model.vis.global_.offwidth = width
        env.model.vis.global_.offheight = height
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.camera = mujoco.MjvCamera()
        # high inside the room (not past the walls): base, arm, bin and doorway in one shot
        self.camera.distance = distance
        self.camera.azimuth = 125
        self.camera.elevation = -55
        self.follow = self._ROOM.copy()
        self.camera.lookat[:] = self.follow
        self.writer = imageio.get_writer(
            path, fps=fps, macro_block_size=1, ffmpeg_params=['-crf', '18'])
        self.on = False
        advance, reset = env._advance_physics, env.reset

        def recorded_advance(dt):
            advance(dt)
            if self.on:
                bx, by = env.base_pose[0], env.base_pose[1]
                # track the robot a bit, but keep lookat inside the walls
                target = 0.7 * self._ROOM + 0.3 * np.array([bx, by, 0.25])
                target[0] = float(np.clip(target[0], -1.0, 2.5))
                target[1] = float(np.clip(target[1], -1.2, 1.2))
                self.follow += 0.1 * (target - self.follow)
                self.camera.lookat[:] = self.follow
                self.renderer.update_scene(env.data, self.camera)
                self.writer.append_data(self.renderer.render())

        def recorded_reset(*args, **kwargs):
            self.on = False
            result = reset(*args, **kwargs)
            self.follow[:] = self._ROOM
            self.camera.lookat[:] = self.follow
            self.on = True
            return result

        env._advance_physics, env.reset = recorded_advance, recorded_reset

    def close(self):
        self.writer.close()
        self.renderer.close()


def move_object(env, ctrl, goal, grip, track_object=True, max_steps=300, tol=0.008, vmax=0.3):
    """Move the arm with the base still until the object (or the pinch point) is at goal."""
    for _ in range(max_steps):
        pinch = env.data.site_xpos[ctrl.pinch_id]
        here = env.real_object_pos if track_object else pinch
        err = np.asarray(goal, dtype=float) - here
        if np.linalg.norm(err) < tol:
            return True
        qd = ctrl._solve(np.clip(err, -0.08, 0.08), np.array([0.0, 0.0, -1.0]),
                         base_locked=True, posture_gain=0.0)
        qd[6:] = 0.0
        vel = np.clip(ctrl._to_action(qd, grip, 4)[:6] * 2.5, -vmax, vmax)
        env._drive_arm(env.joint_positions[:6] + vel * 0.2, 0.2)
        env._drive_gripper(0.8 if grip > 0 else 0.0)
        env._drive_base(0.0, 0.0)
        env._advance_physics(0.2)
    return False


def run_glass(env, ctrl, seed=0, log=lambda line: None):
    """Fetch the glass from the counter outside and stand it on the low table."""
    env.reset(seed=seed)
    ctrl.reset()
    env.max_episode_steps = 2500
    ctrl.grasp_z_offset = GLASS_GRASP_Z
    route = CarryRoute([PLACE_XY])
    watch = SpillWatch()
    hits = set()
    start_z = float(env.object_start_pos[2])
    goal = np.array([PLACE_XY[0], PLACE_XY[1], GLASS_Z])
    spilled = False

    advance = env._advance_physics

    def checked_advance(dt):
        nonlocal spilled
        advance(dt)
        route.update(env.base_pose[:2])
        hits.update(wall_hits(env))
        spilled |= watch.step(env._cube_tilt_deg(), env.real_object_pos[2] > start_z + 0.03)

    env._advance_physics = checked_advance

    def held():
        return env.real_object_pos[2] > start_z + 0.015

    def result(stage):
        obj = env.real_object_pos
        off = float(np.linalg.norm(obj[:2] - goal[:2]))
        clear = float(np.linalg.norm(env.data.site_xpos[ctrl.pinch_id] - obj))
        tilt = float(env._cube_tilt_deg())
        placed = (stage == 'done' and off < 0.08 and abs(obj[2] - GLASS_Z) < 0.01
                  and tilt < 5.0 and clear > 0.08)
        return dict(
            ok=placed and not spilled and not hits and route.went_out and route.came_back,
            stage=stage, placed=placed, spilled=spilled, off_target=round(off, 3),
            final_tilt=round(tilt, 1), peak_tilt=round(watch.peak, 1),
            wall_hits=sorted(hits), out=route.went_out, back=route.came_back)

    if not drive_base(env, route, PARK_XY, PARK_YAW):
        return result('drive_out')
    log(f'glass at counter, base=({env.base_pose[0]:.2f},{env.base_pose[1]:.2f})')
    for _ in range(600):
        env.step(ctrl.act())
        if env.current_phase >= 4:
            break
    else:
        return result('pick')
    _stop_base(env)

    x, y, yaw = env.base_pose
    tuck = (x + TUCK_REACH * math.cos(yaw), y + TUCK_REACH * math.sin(yaw), CARRY_Z)
    move_object(env, ctrl, tuck, 1.0, track_object=False, tol=0.02,
                vmax=GLASS_TUCK_VMAX)
    if not held():
        return result('tuck')

    dock = (PLACE_XY[0] - REACH, PLACE_XY[1])
    for waypoint, heading in (((-1.9, 0.0), 0.0), ((-0.9, 0.0), None), (dock, 0.0)):
        if not drive_base(env, route, waypoint, heading) or not held():
            return result('carry')

    above = goal + (0.0, 0.0, 0.05)
    # hover point only: the loaded arm sags about 2.3 cm here, lowering keeps its own tolerance
    if not move_object(env, ctrl, above, 1.0, tol=0.03) or not held():
        return result('reach')
    move_object(env, ctrl, goal, 1.0, tol=0.005)
    for _ in range(8):
        env._drive_gripper(0.0)
        env._advance_physics(0.2)
    pinch = env.data.site_xpos[ctrl.pinch_id].copy()
    move_object(env, ctrl, pinch + (0.0, 0.0, 0.12), -1.0, track_object=False, tol=0.02)
    for _ in range(10):
        env._advance_physics(0.2)
    return result('done')


def _retract_arm(env, ctrl):
    """After the place, open the gripper and lift it clear with the base still."""
    for _ in range(8):
        env._drive_gripper(0.0)
        env._advance_physics(0.2)
    pinch = env.data.site_xpos[ctrl.pinch_id].copy()
    move_object(env, ctrl, pinch + (0.0, 0.0, 0.12), -1.0, track_object=False, tol=0.02)


def run_carry(env, ctrl, route, watch=None, max_steps=2000, seed=0):
    """One whole-body episode. `watch` counts a spill while the object is off the surface."""
    env.reset(seed=seed)
    ctrl.reset()
    env.max_episode_steps = max_steps
    info = {}
    spilled = False
    dropped = False
    steps = 0
    start_z = float(env.object_start_pos[2])
    hits = set()
    for steps in range(1, max_steps + 1):
        route.update(env.base_pose[:2])
        if env.current_phase >= 4:
            env.target_pos[0], env.target_pos[1] = route.goal
        action = ctrl.act()
        _, _, term, trunc, info = env.step(action)
        hits |= wall_hits(env)
        if env.current_phase == 5 and route.i < len(route.waypoints) - 1:
            env.current_phase = 4  # reached a waypoint, not the table
        obj = env.real_object_pos
        lifted = obj is not None and obj[2] > start_z + 0.03
        if obj is not None and obj[2] < start_z - 0.05 and env.current_phase >= 3:
            dropped = True
            break
        if watch is not None and watch.step(env._cube_tilt_deg(), lifted):
            spilled = True
            break
        if term or trunc:
            break
    placed = bool(info.get('is_success')) and not spilled and not dropped
    if placed:
        _retract_arm(env, ctrl)
    return dict(
        placed=placed, spilled=spilled, dropped=dropped, steps=steps,
        went_out=route.went_out, came_back=route.came_back, door_y=round(route.door_y, 3),
        door_clear=doorway_clear(route.door_y) if route.door_y else True,
        peak_tilt=None if watch is None else round(watch.peak, 1),
        wall_hits=sorted(hits),
        obj_z=None if env.real_object_pos is None else round(float(env.real_object_pos[2]), 3),
    )


def run_doorway(env, ctrl, seed=0, max_steps=2000):
    """Pick the cube, drive it out through the doorway and back, then place it.

    The base follows its own waypoints with the arm tucked, as in the glass stage.
    Leaving the drive to the whole-body controller stalled short of the far waypoint.
    """
    env.reset(seed=seed)
    ctrl.reset()
    env.max_episode_steps = max_steps
    route = CarryRoute([PLACE_XY])
    hits = set()
    advance = env._advance_physics

    def checked_advance(dt):
        advance(dt)
        route.update(env.base_pose[:2])
        hits.update(wall_hits(env))

    env._advance_physics = checked_advance
    start_z = float(env.object_start_pos[2])

    def result(placed, stage):
        return dict(
            placed=placed, stage=stage, went_out=route.went_out, came_back=route.came_back,
            door_clear=doorway_clear(route.door_y) if route.door_y else True,
            wall_hits=sorted(hits))

    def held():
        return env.real_object_pos[2] > start_z + 0.015

    for _ in range(600):
        env.step(ctrl.act())
        if env.current_phase >= 4:
            break
    else:
        return result(False, 'pick')
    _stop_base(env)

    x, y, yaw = env.base_pose
    tuck = (x + TUCK_REACH * math.cos(yaw), y + TUCK_REACH * math.sin(yaw), CARRY_Z)
    move_object(env, ctrl, tuck, 1.0, track_object=False, tol=0.02)
    dock = (PLACE_XY[0] - REACH, PLACE_XY[1])
    path = (((-0.9, 0.0), None), ((-2.05, 0.0), None), ((-0.9, 0.0), 0.0), (dock, 0.0))
    for waypoint, heading in path:
        if not drive_base(env, route, waypoint, heading) or not held():
            return result(False, 'carry')

    env.target_pos[0], env.target_pos[1] = PLACE_XY
    env.current_phase = 4  # carrying, so the controller goes on to the place
    info = {}
    for _ in range(600):
        _, _, term, trunc, info = env.step(ctrl.act())
        if term or trunc:
            break
    placed = bool(info.get('is_success'))
    if placed:
        _retract_arm(env, ctrl)
    return result(placed, 'done' if placed else 'place')


def run_all(out_path, record=None, seed=0, hd=720):
    """Room pick, doorway carry, then the glass. One episode each, written to out_path."""
    lines = []

    def log(line):
        print(line, flush=True)
        lines.append(line)
        with open(out_path, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')

    @contextlib.contextmanager
    def stage(kind, name):
        env, ctrl = _stage_env(True, kind, arm_visuals=bool(record))
        recorder = (Recorder(env, os.path.join(record, f'{name}.mp4'), hd=hd)
                    if record else None)
        try:
            yield env, ctrl
        finally:
            if recorder:
                recorder.close()
            env.close()

    log(f'room carry, seed {seed}, tilt over {SPILL_DEG:.0f} deg for 3 ticks counts as a spill')
    with stage('cube', 'room_pick') as (env, ctrl):
        rec = run_carry(env, ctrl, CarryRoute([PLACE_XY]), max_steps=1200, seed=seed)
        ok = rec['placed'] and not rec['wall_hits']
        log(f'room_pick ok={ok} placed={rec["placed"]} steps={rec["steps"]} '
            f'dropped={rec["dropped"]} wall_hits={rec["wall_hits"]}')

    with stage('cube', 'doorway') as (env, ctrl):
        rec = run_doorway(env, ctrl, seed=seed)
        ok = (rec['placed'] and rec['went_out'] and rec['came_back'] and rec['door_clear']
              and not rec['wall_hits'])
        log(f'doorway ok={ok} placed={rec["placed"]} stage={rec["stage"]} '
            f'out={rec["went_out"]} back={rec["came_back"]} '
            f'door_clear={rec["door_clear"]} wall_hits={rec["wall_hits"]}')
    with stage('glass', 'glass') as (env, ctrl):
        rec = run_glass(env, ctrl, seed=seed, log=log)
        log('glass ' + ' '.join(f'{k}={v}' for k, v in rec.items()))
    log('done')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Room pick, doorway carry, glass to the table')
    parser.add_argument(
        '--out', default='/home/asimov/pickplace-rl-mobile/docs/room_carry_result.txt')
    parser.add_argument('--record', metavar='DIR', help='save one mp4 per stage in DIR')
    parser.add_argument('--hd', type=int, choices=(720, 1080), default=720,
                        help='record height: 720 (1280x720) or 1080 (1920x1080)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        os.environ.setdefault('MUJOCO_GL', 'glfw')  # EGL does not import on this machine
    run_all(args.out, record=args.record, seed=args.seed, hd=args.hd)


if __name__ == '__main__':
    main()
