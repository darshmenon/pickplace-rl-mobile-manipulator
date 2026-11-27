"""The release after a place: open, retract, and confirm only a flat, still cube. No sim."""

import numpy as np

from pickplace_rl_mobile.grasp_check import RETRACT_RISE, ReleaseSequence

PINCH = np.array([0.5, 0.14, 0.15])
CLEAR = PINCH + [0.0, 0.0, RETRACT_RISE]
REST = [0.5, 0.14, 0.1325]


def settled(cube_at, ticks=60):
    r = ReleaseSequence(PINCH, rest_z=0.1325, max_ticks=20)
    r.step(0.0, cube_at(0), PINCH)
    r.step(0.0, cube_at(0), CLEAR)
    for i in range(ticks):
        r.step(0.0, cube_at(i), CLEAR)
    return r


def test_stages_in_order_and_confirms_a_resting_cube():
    r = ReleaseSequence(PINCH, rest_z=0.1325)
    assert r.step(0.2, REST, PINCH) == 'open'
    assert r.step(0.0, REST, PINCH) == 'retract'
    assert r.step(0.0, REST, PINCH) == 'retract'
    assert r.step(0.0, REST, CLEAR) == 'settle'
    for _ in range(4):
        assert r.step(0.0, REST, CLEAR) == 'settle'
        assert not r.ok
    assert r.step(0.0, REST, CLEAR) == 'done'
    assert r.ok


def test_raised_or_tilted_cube_is_not_confirmed():
    r = settled(lambda i: [0.5, 0.14, 0.146])
    assert r.stage == 'done' and not r.ok
    assert r.reason == 'cube not at rest height'


def test_dragged_cube_is_not_confirmed():
    r = settled(lambda i: [0.45 + 0.003 * i, 0.14, 0.1325])
    assert r.stage == 'done' and not r.ok
    assert r.reason == 'cube still moving'


def test_stuck_gripper_or_arm_ends_in_failure():
    r = ReleaseSequence(PINCH, rest_z=0.1325, max_ticks=3)
    for _ in range(3):
        r.step(0.3, REST, PINCH)
    assert r.stage == 'done' and r.reason == 'gripper did not open'
    r = ReleaseSequence(PINCH, rest_z=0.1325, max_ticks=3)
    for _ in range(4):
        r.step(0.0, REST, PINCH)
    assert r.stage == 'done' and r.reason == 'gripper did not retract' and not r.ok
