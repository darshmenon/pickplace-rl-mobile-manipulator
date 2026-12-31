#!/usr/bin/env python3
"""
Whole-body controller (WBC) baseline for the MuJoCo mobile-manipulator env.

Resolved-rate control over the stacked 9-DoF body [6 arm joints, base linear
(along heading), base yaw]. The Jacobian comes straight from MuJoCo
(mj_jacSite), so the base and arm are solved together in one weighted
damped-least-squares problem instead of a locked-base arm IK plus a separate
base P-controller:

    min_qd  |J qd - e|^2 + qd^T W qd         W penalises base motion more than
                                              arm motion, so the base only
                                              moves when the arm runs out of
                                              reach
    qd += N * k (q_nom - q)                   N = null-space projector, pulls
                                              the arm toward a nominal posture

Task rows: EE position (3) plus tool-axis alignment (3, rank 2). A small
state machine over the env's own phase counter picks the target and gripper
command, and the result is mapped back into the env's normalised 9-D action
so the controller goes through exactly the same step() interface as a policy.

  python3 -m pickplace_rl_mobile.wbc_baseline --episodes 5 --ee-site pinch
"""

import argparse

import numpy as np
import mujoco

from pickplace_rl_mobile.pickplace_env_base import add_success_rule_args
from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo

# Position-actuator gains of the six arm joints (mujoco_assets/ur3), used for
# gravity feedforward: env.step() anchors each target to the *measured* joint
# angle, so without it gravity droop accumulates every control step.
_ARM_KP = np.array([1500.0, 1500.0, 1500.0, 500.0, 500.0, 500.0])
_ARM_MAX_VEL = 0.5    # rad/s, the largest joint speed env.step() can realise from an action
_GRAV_FF = 1.0        # gravity feedforward scale (1 = full)
_ACTION_TO_VEL = 2.5   # env.step(): joint vel = clip(2.5 * action, +-0.5) rad/s
_ARM_DT = 0.2          # env.step() integrates joint velocity over this long
_LIFT_Z = 0.25         # flange height the env's lift phase wants
_HOVER_HEIGHT = 0.06   # pinch height above the cube centre before the final descent

# Top-down reach posture (tool axis straight down, pinch ~0.45 m ahead of the
# chassis at cube height), found by collision-checked IK against the MuJoCo
# model. A horizontal side grasp collides with the platform: the arm base is
# only 0.18 m off the floor.
_Q_NOMINAL = np.array([-0.254, 0.526, -1.38, -0.716, -1.571, 0.0])
# Collision-free joint-space waypoint between the env's reset pose and the
# nominal posture (the straight joint-space line drags the gripper through the
# platform edge). Found by sampling around the line with a contact check.
_Q_WAYPOINT = np.array([-0.384, -0.079, -0.617, -0.026, -0.809, 0.039])
_RAISE_HEIGHT = 0.20   # free-air lift before the tool is aligned
_DOWN = np.array([0.0, 0.0, -1.0])
_GRASP_Z_OFFSET = 0.0  # pinch target height relative to the cube centre


def cube_unreachable(base_xy, cube_xy, reach_max=0.56):
    """True if the cube starts farther from the base centre than the arm can reach.

    In the MuJoCo scene the chassis front starts 1 mm from the platform edge, so the base can never
    drive closer than x of about 0.124 m; the pinch then stops at 0.515 to 0.56 m from the base
    centre (docs/base_stays_put.md). 0.56 flagged 21 of 33 stalls and no passing seed on seeds 9000
    to 9099 (domain randomised, in sample).
    """
    return float(np.hypot(cube_xy[0] - base_xy[0], cube_xy[1] - base_xy[1])) > reach_max


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class WholeBodyController:
    def __init__(self, env: PickPlaceEnvMuJoCo, ee_site='pinch',
                 base_weight=2.0, arm_weight=0.02, damping=1e-3, lock_base_fine=False,
                 q_nom=None, use_external=False, grav_ff=_GRAV_FF, grasp_tol=0.02, descend_tol=0.012,  # noqa: E501
                 max_regrasps=0, yaw_pull=0.0, stall_steps=0, stall_relax=0.5, trace=False,
                 reach_max=0.0, contact_close=0):
        # use_external=False sends everything through the normalised 9-D action,
        # so recorded demos are exactly reproducible by a policy
        self.env = env
        # opt-in: after a failed lift (env falls from phase 3 back to 2) open and try again,
        # at most this many times, then stop. While retrying, the base returns to where the
        # episode started and holds still for the lift. Nothing changes before the first
        # failed lift. 0 keeps the single-attempt behaviour.
        self.max_regrasps = int(max_regrasps)
        # opt-in: a null-space pull of the base yaw back toward zero. Base yaw and shoulder pan
        # are redundant for the pinch position, and a far cube can pull the base round by about
        # 100 degrees. It stops that swing, but it did not stop the far-cube stall (level 1c).
        # 0 keeps the old behaviour.
        self.yaw_pull = float(yaw_pull)
        # opt-in: the descent only starts once the xy error is under descend_tol. A pinch that
        # settles just outside it hovers until the step limit. After this many steps in the advance
        # stage without the descent starting, back off to the hover height and try again with
        # descend_tol widened by stall_relax of itself per stall (docs/descend_failure_cause.md).
        # 0 keeps the old behaviour.
        self.stall_steps = int(stall_steps)
        # opt-in: on the first approach step, stand still and set self.unreachable if the cube
        # starts farther than reach_max from the base centre. It labels the seed, it does not
        # make it pass.
        # 0 keeps the old behaviour.
        self.reach_max = float(reach_max)
        # opt-in: close the gripper once both pads have touched the cube for this many steps in a
        # row, whatever the xy error. The normal close needs the pinch within grasp_tol and the
        # descent latch, and in some stalls the cube is already between the fingers 2 to 3 cm off
        # (docs/unflagged_stalls.md). 0 keeps the old behaviour.
        self.contact_close = int(contact_close)
        self._pad_names = None
        # opt-in: record one row per step in the approach and descend phases (xy error, z gap,
        # stage, latch, stalls) in self.trace, to see why a descend stalls. Off by default.
        self.trace_on = bool(trace)
        self.stall_relax = float(stall_relax)
        self.use_external = use_external
        self.descend_tol = descend_tol  # xy error that releases the final descent
        self.grasp_z_offset = _GRASP_Z_OFFSET  # the glass stage grips higher
        self.grasp_tol = grasp_tol  # pinch-to-cube distance at which the gripper closes
        self.grav_ff = grav_ff  # 0 on a real/Gazebo arm whose controller holds its own gravity
        self.model, self.data = env.model, env.data
        self.ee_site = ee_site
        self.site_id = self.model.site('gripper_pinch' if ee_site == 'pinch'
                                       else 'attachment_site').id
        self.pinch_id = self.model.site('gripper_pinch').id
        self.flange_id = self.model.site('attachment_site').id
        self.arm_dofs = np.asarray(env._arm_qvel_adr)
        self.base_dofs = np.array([env._base_x_qvel, env._base_y_qvel, env._base_yaw_qvel])
        # yaw is stiffer than forward motion: base yaw and shoulder pan are redundant
        # for the EE position and would otherwise drift against each other
        self.W = np.diag([arm_weight] * 6 + [base_weight, 5.0 * base_weight])
        self.damping = damping
        self.lock_base_fine = lock_base_fine
        self.q_nom = _Q_NOMINAL if q_nom is None else np.asarray(q_nom)
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))
        self.reset()

    def reset(self):
        self.stage = 'raise'
        self._raise_tgt = None
        self._descend = False
        self.trace = []
        self._pad_steps = 0
        self.contact_close_step = None   # act() count when the contact close first fired
        self.unreachable = False
        self._reach_checked = False
        self._step_id = 0
        self._waiting = 0   # steps in advance stage with the descent not started
        self.stalls = 0     # stall retreats made this episode
        self.hold = 0
        self.regrasps = 0
        self.gave_up = False
        self._last_phase = None
        self._home = None  # base pose at the first step, where retries are made from

    # ------------------------------------------------------------------
    def _jacobian(self, site_id):
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, site_id)
        theta = self.env.base_pose[2]
        c, s = np.cos(theta), np.sin(theta)

        def cols(j):
            arm = j[:, self.arm_dofs]
            v = c * j[:, self.base_dofs[0]] + s * j[:, self.base_dofs[1]]
            w = j[:, self.base_dofs[2]]
            return np.column_stack([arm, v, w])

        return cols(self._jp), cols(self._jr)

    def _solve(self, pos_err, axis_des, gain_p=3.0, gain_o=3.0, w_orient=0.8,
               posture_gain=0.2, base_locked=False):
        jp, jr = self._jacobian(self.site_id)
        axis = self.data.site_xmat[self.site_id].reshape(3, 3)[:, 2]
        # d(axis)/dt = -[axis]x * omega ; drive axis toward axis_des
        ja = -_skew(axis) @ jr
        ja[:, 6:] = 0.0  # base is no use for tool tilt; keep it for position only
        va = gain_o * (axis_des - axis)
        J = np.vstack([jp, w_orient * ja])
        e = np.concatenate([gain_p * pos_err, w_orient * va])
        W = self.W.copy()
        if base_locked:
            W[6:, 6:] *= 1e4
        A = J.T @ J + W + self.damping * np.eye(8)
        qd = np.linalg.solve(A, J.T @ e)
        # null-space posture pull on the arm joints only
        N = np.eye(8) - np.linalg.solve(A, J.T @ J)
        q = self.env.joint_positions[:6]
        qd_post = np.zeros(8)
        qd_post[:6] = posture_gain * (self.q_nom - q)
        if self.yaw_pull:
            yaw = self.env.base_pose[2]
            qd_post[7] = -self.yaw_pull * np.arctan2(np.sin(yaw), np.cos(yaw))
        return qd + N @ qd_post

    def _pads_on_cube(self):
        """True if a left pad and a right pad geom both touch the cube right now."""
        m, d = self.model, self.data
        if self._pad_names is None:
            left, right = set(), set()
            for i in range(m.nbody):
                n = m.body(i).name
                if n.startswith('gripper_left') and n.endswith('pad'):
                    left.add(i)
                elif n.startswith('gripper_right') and n.endswith('pad'):
                    right.add(i)
            self._pad_names = (left, right, m.geom('object_geom').id)
        left, right, obj_geom = self._pad_names
        hit_l = hit_r = False
        for k in range(d.ncon):
            c = d.contact[k]
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if o == obj_geom:
                    b = int(m.geom_bodyid[g])
                    hit_l = hit_l or b in left
                    hit_r = hit_r or b in right
        return hit_l and hit_r

    def _pose_row(self, obj, ee):
        """Base, cube and pinch position, arm joints, distance to the nearest joint limit."""
        env = self.env
        q = np.asarray(env.joint_positions[:6], dtype=float)
        jid = [int(np.where(self.model.jnt_qposadr == a)[0][0]) for a in env._arm_qpos_adr]
        lo, hi = self.model.jnt_range[jid, 0], self.model.jnt_range[jid, 1]
        limited = self.model.jnt_limited[jid].astype(bool)
        margin = np.where(limited, np.minimum(q - lo, hi - q), np.inf)
        bx, by, bth = env.base_pose
        row = dict(base_x=float(bx), base_y=float(by), base_yaw=float(bth),
                   cube_x=float(obj[0]), cube_y=float(obj[1]), cube_z=float(obj[2]),
                   ee_x=float(ee[0]), ee_y=float(ee[1]), ee_z=float(ee[2]),
                   cube_dist_base=float(np.hypot(obj[0] - bx, obj[1] - by)),
                   q_margin=float(margin.min()), q_margin_joint=int(margin.argmin()),
                   ncon=int(self.data.ncon))
        row.update({f'q{i}': float(q[i]) for i in range(6)})
        row['base_lin_actual'] = float(getattr(env, '_cmd_linear', 0.0))
        axis = self.data.site_xmat[self.site_id].reshape(3, 3)[:, 2]
        row['tool_tilt_deg'] = float(np.degrees(np.arccos(np.clip(axis @ _DOWN, -1.0, 1.0))))
        return row

    # ------------------------------------------------------------------
    def act(self):
        self._step_id += 1
        env, d = self.env, self.data
        phase = env.current_phase
        obj = env.real_object_pos
        flange = d.site_xpos[self.flange_id]  # noqa: F841
        pinch = d.site_xpos[self.pinch_id]  # noqa: F841
        ee = d.site_xpos[self.site_id]
        bx, by, bth = env.base_pose
        heading = np.array([np.cos(bth), np.sin(bth), 0.0])  # noqa: F841

        if self.reach_max and not self._reach_checked and phase in (1, 2):
            self._reach_checked = True
            self.unreachable = cube_unreachable((bx, by), obj[:2], self.reach_max)
        if self.unreachable:
            return self._to_action(np.zeros(8), -1.0, phase)

        if self.max_regrasps and self._last_phase == 3 and phase == 2:
            if self.regrasps < self.max_regrasps:
                self.regrasps += 1
                self.stage = 'hover'
                self._descend = False
                self.hold = 0
            else:
                self.gave_up = True
        self._last_phase = phase
        if self._home is None:
            self._home = np.array([bx, by, bth])
        if self.gave_up:
            return self._to_action(np.zeros(8), -1.0, phase)
        retrying = self.regrasps > 0 and phase in (1, 2, 3)

        grip = -1.0
        if self.stage == 'raise' and phase in (1, 2):
            # the reset pose rests the gripper on the platform edge: lift straight
            # up in free air first (arm only, no tool-orientation task)
            if self._raise_tgt is None:
                self._raise_tgt = ee + np.array([0.0, 0.0, _RAISE_HEIGHT])
            if ee[2] > self._raise_tgt[2] - 0.05:
                self.stage = 'hover'
            else:
                qd = self._solve(self._raise_tgt - ee, _DOWN, w_orient=0.0,
                                 posture_gain=0.0, base_locked=True)
                return self._to_action(qd, grip, phase)
        if phase in (1, 2):
            axis_des = _DOWN
            tgt = obj.copy()
            tgt[2] += self.grasp_z_offset
            # the env's grasp gate looks at the flange; the physical grasp needs
            # the pinch point on the cube. ee_site selects which one we servo.
            err_now = np.linalg.norm(tgt - ee)
            # keep the descent vertical: servo XY first, then Z
            if self.stage == 'advance':
                xy_err = np.linalg.norm((tgt - ee)[:2])
                # latch the descent once XY is within finger clearance (hysteresis)
                tol = self.descend_tol * (1.0 + self.stall_relax * self.stalls)
                self._descend = xy_err < tol or (
                    self._descend and xy_err < 2.5 * tol)
                self._waiting = 0 if self._descend else self._waiting + 1
                if self.stall_steps and self._waiting >= self.stall_steps:
                    self.stalls += 1
                    self._waiting = 0
                    self.stage = 'hover'
                if not self._descend:
                    # a real arm sags while XY settles, so pin Z at the hover height
                    tgt[2] = obj[2] + self.grasp_z_offset + \
                        _HOVER_HEIGHT if self.lock_base_fine else ee[2]
            if self.stage == 'hover':
                tgt = tgt + np.array([0.0, 0.0, _HOVER_HEIGHT])
                if np.linalg.norm(tgt - ee) < (0.015 if self.lock_base_fine else 0.04):
                    self.stage = 'advance'
            if self.contact_close:
                self._pad_steps = self._pad_steps + 1 if self._pads_on_cube() else 0
            contact_ready = bool(self.contact_close) and self._pad_steps >= self.contact_close
            if self.stage == 'advance':
                if (err_now < self.grasp_tol and self._descend) or contact_ready:
                    if contact_ready and self.contact_close_step is None:
                        self.contact_close_step = self._step_id
                    self.hold += 1
                    grip = 1.0
                elif self.hold > 0:
                    grip = 1.0
            pos_err = tgt - ee
            if self.trace_on:
                gap = obj + np.array([0.0, 0.0, self.grasp_z_offset]) - ee
                self.trace.append(dict(
                    phase=int(phase), stage=self.stage, xy_err=float(np.linalg.norm(gap[:2])),
                    z_gap=float(-gap[2]), latched=bool(self._descend), stalls=self.stalls,
                    waiting=self._waiting, hold=self.hold, step_id=self._step_id,
                    **self._pose_row(obj, ee)))
        elif phase == 3:
            grip = 1.0
            axis_des = _DOWN
            tgt = ee.copy()
            tgt[2] = _LIFT_Z + 0.02  # env lift gate is on the controlled point's height
            pos_err = tgt - ee
        elif phase == 4:
            grip = 1.0
            axis_des = _DOWN
            tgt = ee.copy()
            tgt[:2] = env.target_pos[:2]
            tgt[2] = _LIFT_Z
            pos_err = tgt - ee
        else:  # phase 5, place
            axis_des = _DOWN
            # servo the flange onto the target (env success test) when ee_site is
            # flange, otherwise put the pinch point there
            tgt = env.target_pos.astype(float).copy()
            pos_err = tgt - ee
            grip = 1.0 if np.linalg.norm(pos_err) > 0.05 else -1.0

        fine = self.stage == 'advance' and phase in (1, 2)
        qd = self._solve(np.clip(pos_err, -0.3, 0.3), axis_des,
                         gain_p=6.0 if fine else 3.0, posture_gain=0.0 if fine else 0.2,
                         base_locked=retrying or (
                             fine and self.lock_base_fine and np.linalg.norm(pos_err[:2]) < 0.03
                             and np.hypot(ee[0] - bx, ee[1] - by) < 0.45))
        if retrying:
            # the arm alone does the reaching, the base only goes back to its start pose
            qd[6:] = 0.0
            if phase != 3:
                back = float((self._home[:2] - np.array([bx, by])) @ heading[:2])
                turn = (self._home[2] - bth + np.pi) % (2 * np.pi) - np.pi
                qd[6] = np.clip(1.5 * back, -0.15, 0.15)
                qd[7] = np.clip(1.5 * turn, -0.5, 0.5)
        if phase in (4, 5):
            # carrying the cube the arm alone runs out of reach (and torque): turn
            # the base toward the goal and drive it in, the arm tracks on top
            to_t = env.target_pos[:2] - np.array([bx, by])
            dist = float(np.linalg.norm(to_t))
            yaw_err = float(np.arctan2(to_t[1], to_t[0]) - bth)
            yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
            qd[7] = np.clip(1.5 * yaw_err, -0.8, 0.8) if dist > 0.25 else 0.0
            qd[6] = np.clip(1.0 * (dist - 0.30), 0.0, 0.25) if abs(yaw_err) < 0.5 else 0.0
        return self._to_action(qd, grip, phase)

    def _to_action(self, qd, grip, phase):
        # joint velocity = task-space solution + gravity feedforward, capped at
        # what the env can realise; sent through the 9-D action (default) or the
        # env.external_joint_vels hook.
        arm = qd[:6] + self.grav_ff * self.data.qfrc_bias[self.arm_dofs] / (_ARM_KP * _ARM_DT)
        peak = np.max(np.abs(arm))
        if peak > _ARM_MAX_VEL:
            arm = arm * (_ARM_MAX_VEL / peak)
        a = np.zeros(9, dtype=np.float32)
        if self.use_external:
            self.env.external_joint_vels = arm
        else:
            a[:6] = np.clip(arm / _ACTION_TO_VEL, -1, 1)
        a[6] = grip
        a[7] = np.clip(qd[6] / 0.5, -1, 1)
        a[8] = np.clip(qd[7] / 1.0, -1, 1)
        if self.trace_on and self.trace and self.trace[-1].get('step_id') == self._step_id:
            # the env turns the action into base_linear = a[7] * 0.5 m/s, base_angular = a[8] * 1.0
            self.trace[-1].update(cmd_lin=float(a[7]) * 0.5, cmd_yaw=float(a[8]))
        return a


def run_episode(env, ctrl, seed, max_steps=None, on_step=None):
    """on_step(env) is called after the reset and after every env.step (default None, off)."""
    env.reset(seed=seed)
    ctrl.reset()
    if on_step is not None:
        on_step(env)
    path = [env.base_pose[:2].copy()]
    steps = 0
    info = {}
    done = False
    total = 0.0
    while not done:
        a = ctrl.act()
        if getattr(ctrl, 'unreachable', False):
            break  # the cube starts out of reach, labelled and counted as a failure, not dropped
        _, r, term, trunc, info = env.step(a)
        if on_step is not None:
            on_step(env)
        total += r
        steps += 1
        path.append(env.base_pose[:2].copy())
        done = term or trunc or (max_steps is not None and steps >= max_steps)
    travel = float(np.linalg.norm(np.diff(np.array(path), axis=0), axis=1).sum())
    obj = env.real_object_pos
    return dict(success=bool(info.get('is_success')), max_phase=int(info.get('max_phase', getattr(env, 'current_phase', 0))),  # noqa: E501
                verified=int(info.get('verified_grasps', 0)), steps=steps, reward=total,
                base_travel=travel,
                obj_target_err=float(np.linalg.norm(obj[:2] - env.target_pos[:2])),
                obj_z=float(obj[2]), unreachable=bool(getattr(ctrl, 'unreachable', False)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--ee-site', choices=['pinch', 'flange'], default='pinch')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-regrasps', type=int, default=0,
                   help='retries after a failed lift (default 0, off)')
    add_success_rule_args(p)
    args = p.parse_args()
    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site=args.ee_site, cube_success=args.cube_success)
    ctrl = WholeBodyController(env, ee_site=args.ee_site, max_regrasps=args.max_regrasps)
    for i in range(args.episodes):
        print(run_episode(env, ctrl, args.seed + i))


if __name__ == '__main__':
    main()
