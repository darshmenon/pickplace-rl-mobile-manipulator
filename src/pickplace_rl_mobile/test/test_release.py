"""The release after a place: open, retract, and confirm only a flat, still cube. No sim."""

import numpy as np

from pickplace_rl_mobile.grasp_check import (
    DROP_TICKS, RETRACT_RISE, DropDetector, ReleaseSequence, cube_fallen)

PINCH = np.array([0.5, 0.14, 0.15])
CLEAR = PINCH + [0.0, 0.0, RETRACT_RISE]
REST = [0.5, 0.14, 0.1325]


def settled(cube_at, ticks=60):
    r = ReleaseSequence(rest_z=0.1325, max_ticks=20)
    r.step(0.0, cube_at(0), PINCH)
    r.step(0.0, cube_at(0), CLEAR)
    for i in range(ticks):
        r.step(0.0, cube_at(i), CLEAR)
    return r


def test_stages_in_order_and_confirms_a_resting_cube():
    r = ReleaseSequence(rest_z=0.1325)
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
    r = ReleaseSequence(rest_z=0.1325, max_ticks=3)
    for _ in range(3):
        r.step(0.3, REST, PINCH)
    assert r.stage == 'done' and r.reason == 'gripper did not open'
    r = ReleaseSequence(rest_z=0.1325, max_ticks=3)
    for _ in range(4):
        r.step(0.0, REST, PINCH)
    assert r.stage == 'done' and r.reason == 'gripper did not retract' and not r.ok


def test_retract_goes_up_from_where_the_arm_is_once_open():
    r = ReleaseSequence(rest_z=0.1325)
    r.step(0.2, REST, PINCH)
    crept = PINCH + [0.04, 0.0, 0.0]
    r.step(0.0, REST, crept)
    assert np.allclose(r.target, crept + [0.0, 0.0, RETRACT_RISE])


def test_drop_needs_a_cube_that_stays_far_from_the_gripper():
    d = DropDetector()
    lagging = PINCH + [-0.07, 0.025, -0.045]  # seen while a cube was still carried
    assert not any(d.step(lagging, PINCH) for _ in range(10))
    left_behind = PINCH + [-0.05, -0.095, -0.045]  # seen after a real drop
    seen = [d.step(left_behind, PINCH) for _ in range(DROP_TICKS)]
    assert seen == [False] * (DROP_TICKS - 1) + [True]
    assert not d.step(PINCH, PINCH)


def test_cube_on_the_floor_counts_as_fallen_but_a_resting_or_lifted_one_does_not():
    assert cube_fallen(0.045, 0.1325)
    assert not cube_fallen(0.1325, 0.1325)
    assert not cube_fallen(0.24, 0.1325)
    assert not cube_fallen(0.12, 0.1325)
