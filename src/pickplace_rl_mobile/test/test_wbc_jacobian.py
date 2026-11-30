"""The whole-body controller's Jacobian against finite differences of the site position.

Columns are the six arm joints, base forward speed (in the heading frame) and base yaw rate.
Also checks the kinematic shadow the Gazebo node builds (qpos written by hand, then mj_forward)
gives the same Jacobian as the simulated state it mirrors. MuJoCo only, no ROS.
"""

import mujoco
import numpy as np
import pytest

pytest.importorskip('mujoco')

from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo  # noqa: E402
from pickplace_rl_mobile.wbc_baseline import WholeBodyController  # noqa: E402

EPS = 1e-6


@pytest.fixture(scope='module')
def rig():
    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site='pinch', cube_success=True)
    env.reset(seed=0)
    return env, WholeBodyController(env, ee_site='pinch')


def _site(env, site_id):
    mujoco.mj_forward(env.model, env.data)
    return env.data.site_xpos[site_id].copy()


def _set(env, q, base):
    d = env.data
    d.qpos[env._arm_qpos_adr] = q
    d.qpos[env._base_x_qpos], d.qpos[env._base_y_qpos], d.qpos[env._base_yaw_qpos] = base
    d.qvel[:] = 0.0
    mujoco.mj_forward(env.model, d)
    env._pull_state()


def _finite_difference(env, ctrl, q, base):
    cols = []
    for i in range(6):
        p = []
        for sign in (1, -1):
            qq = q.copy()
            qq[i] += sign * EPS
            _set(env, qq, base)
            p.append(env.data.site_xpos[ctrl.site_id].copy())
        cols.append((p[0] - p[1]) / (2 * EPS))
    c, s = np.cos(base[2]), np.sin(base[2])
    p = []
    for sign in (1, -1):
        b = base + sign * EPS * np.array([c, s, 0.0])  # forward in the heading frame
        _set(env, q, b)
        p.append(env.data.site_xpos[ctrl.site_id].copy())
    cols.append((p[0] - p[1]) / (2 * EPS))
    p = []
    for sign in (1, -1):
        _set(env, q, base + sign * EPS * np.array([0.0, 0.0, 1.0]))
        p.append(env.data.site_xpos[ctrl.site_id].copy())
    cols.append((p[0] - p[1]) / (2 * EPS))
    _set(env, q, base)
    return np.column_stack(cols)


def _configs(n=8, seed=3):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        q = rng.uniform(-1.2, 1.2, 6)
        base = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-1.0, 1.0)])
        yield q, base


def test_position_jacobian_matches_finite_differences(rig):
    env, ctrl = rig
    for q, base in _configs():
        _set(env, q, base)
        jp, _ = ctrl._jacobian(ctrl.site_id)
        fd = _finite_difference(env, ctrl, q, base)
        assert np.allclose(jp, fd, atol=1e-5), np.abs(jp - fd).max()


def test_flange_jacobian_matches_finite_differences(rig):
    env, ctrl = rig
    q, base = next(_configs(1, seed=9))
    _set(env, q, base)
    jp, _ = ctrl._jacobian(ctrl.flange_id)
    saved, ctrl.site_id = ctrl.site_id, ctrl.flange_id
    try:
        fd = _finite_difference(env, ctrl, q, base)
    finally:
        ctrl.site_id = saved
    assert np.allclose(jp, fd, atol=1e-5)


def test_shadow_state_gives_the_same_jacobian_and_heading(rig):
    env, ctrl = rig
    for q, base in _configs(4, seed=5):
        _set(env, q, base)
        want, _ = ctrl._jacobian(ctrl.site_id)
        pose = env.base_pose.copy()
        # the node's kinematic shadow: fresh qpos from the joint and odometry feeds
        env.data.qpos[:] = 0.0
        _set(env, q, base)
        got, _ = ctrl._jacobian(ctrl.site_id)
        assert np.allclose(env.base_pose, pose) and np.isclose(pose[2], base[2])
        assert np.allclose(got, want)


def test_yaw_pull_is_off_by_default_and_pulls_toward_zero_when_on(rig):
    env, ctrl = rig
    q, base = next(_configs(1, seed=11))
    _set(env, q, np.array([0.0, 0.0, 1.5]))
    err = np.array([0.02, -0.01, 0.0])
    off = ctrl._solve(err, np.array([0.0, 0.0, -1.0]), posture_gain=0.0)
    ctrl.yaw_pull = 1.0
    try:
        on = ctrl._solve(err, np.array([0.0, 0.0, -1.0]), posture_gain=0.0)
    finally:
        ctrl.yaw_pull = 0.0
    assert WholeBodyController(env).yaw_pull == 0.0
    assert on[7] < off[7]  # yaw is positive, so the pull lowers the commanded yaw rate
