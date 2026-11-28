"""Opt-in retry after a failed lift. The env phase is set by hand, no episode is run."""
import mujoco

import numpy as np

from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo
from pickplace_rl_mobile.wbc_baseline import WholeBodyController

import pytest


@pytest.fixture(scope='module')
def env():
    return PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                              ee_site='pinch')


def controller(env, **kw):
    env.reset(seed=3)
    ctrl = WholeBodyController(env, ee_site='pinch', **kw)
    ctrl.stage, ctrl.hold, ctrl._descend = 'advance', 5, True  # as after closing on the cube
    return ctrl


def act(env, ctrl, phase):
    env.current_phase = phase
    return ctrl.act()


def test_default_keeps_the_gripper_closed_after_a_failed_lift(env):
    ctrl = controller(env)
    act(env, ctrl, 3)
    a = act(env, ctrl, 2)
    assert a[6] == 1.0 and ctrl.hold >= 5 and ctrl.regrasps == 0


def test_nothing_changes_before_the_first_failed_lift(env):
    plain = controller(env)
    first = [act(env, plain, p) for p in (2, 3, 4)]
    opted = controller(env, max_regrasps=2)
    again = [act(env, opted, p) for p in (2, 3, 4)]
    assert all(np.array_equal(x, y) for x, y in zip(first, again))


def test_retry_opens_goes_back_to_hover_and_returns_the_base(env):
    ctrl = controller(env, max_regrasps=2)
    act(env, ctrl, 3)
    env.data.qpos[env._base_x_qpos] -= 0.05  # base drifted back during the failed lift
    mujoco.mj_forward(env.model, env.data)
    env._pull_state()
    a = act(env, ctrl, 2)
    assert (ctrl.regrasps, ctrl.hold, ctrl.stage) == (1, 0, 'hover')
    assert a[6] == -1.0 and a[7] > 0.0 and abs(a[8]) < 1e-3
    assert np.any(a[:6] != 0.0)
    act(env, ctrl, 2)
    assert ctrl.regrasps == 1  # one failure counts once
    lift = act(env, ctrl, 3)
    assert np.all(lift[7:] == 0.0)  # the base holds still for the second lift


def test_retries_are_bounded_then_the_controller_stops(env):
    ctrl = controller(env, max_regrasps=1)
    for _ in range(2):
        act(env, ctrl, 3)
        a = act(env, ctrl, 2)
    assert ctrl.regrasps == 1 and ctrl.gave_up
    assert a[6] == -1.0 and np.all(a[7:] == 0.0)
    assert np.array_equal(act(env, ctrl, 2)[7:], [0.0, 0.0])


def test_base_is_free_again_while_carrying_and_reset_clears_the_state(env):
    ctrl = controller(env, max_regrasps=1)
    act(env, ctrl, 3)
    act(env, ctrl, 2)
    assert np.any(act(env, ctrl, 4)[7:] != 0.0)
    ctrl.reset()
    assert (ctrl.regrasps, ctrl.gave_up, ctrl._last_phase, ctrl._home) == (0, False, None, None)
