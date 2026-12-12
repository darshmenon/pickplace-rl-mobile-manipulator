"""Kitchen carry: doorway fit, base drive, spill rule, and the room scene."""

import math

import numpy as np
import pytest

from pickplace_rl_mobile.grasp_check import upright_tilt_deg
from pickplace_rl_mobile.room_task import (
    DOOR_HALF, KITCHEN_XY, PARK_XY, PLACE_XY, CarryRoute, SpillWatch, base_command,
    doorway_clear,
)


def test_glass_tilt_is_about_its_own_axis():
    flat = np.eye(3)
    assert upright_tilt_deg(flat) == pytest.approx(0.0, abs=1e-6)
    on_side = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)  # local z -> world y
    assert upright_tilt_deg(on_side) == pytest.approx(90.0, abs=1e-6)


def test_spill_needs_a_carried_glass_to_stay_tipped():
    watch = SpillWatch(limit=20, ticks=3)
    assert not watch.step(40, lifted=False)  # lying on the counter is not a carry
    assert not watch.step(25, lifted=True)
    assert not watch.step(25, lifted=True)
    assert watch.step(25, lifted=True)
    assert watch.peak == 25


def test_base_turns_before_it_drives_and_stops_at_the_goal():
    lin, ang = base_command(0, 0, 0, (-1, 0), None)
    assert lin == 0.0 and ang != 0.0
    lin, _ = base_command(0, 0, math.pi, (-1, 0), None)
    assert lin > 0
    assert base_command(-2.01, 0, math.pi, PARK_XY, math.pi) == (0.0, 0.0)


def test_kitchen_park_matches_the_bin_standoff():
    # working pick: cube at 0.60, base parked at 0.16
    assert PARK_XY[0] - KITCHEN_XY[0] == pytest.approx(0.44)
    assert KITCHEN_XY[0] < PARK_XY[0]


def test_chassis_fits_the_doorway():
    assert doorway_clear(0.0)
    assert not doorway_clear(0.3)
    assert DOOR_HALF == pytest.approx(0.4)


def test_route_goes_outside_before_the_place():
    route = CarryRoute([(-2.05, 0.0), PLACE_XY])
    assert not route.update((0.16, 0.0))
    assert route.i == 0 and not route.went_out
    assert route.update((-2.1, 0.0))  # arrived outside, so the next goal is the place
    assert route.went_out and route.i == 1
    assert route.goal == PLACE_XY
    route.update((0.5, 0.0))
    assert route.came_back
    assert route.door_y == 0.0


def test_room_glass_scene_puts_the_glass_on_the_counter():
    pytest.importorskip('mujoco')
    import mujoco
    from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo

    env = PickPlaceEnvMuJoCo(
        enable_assist=False, whole_body=True, curriculum_stage=0,
        ee_site='pinch', cube_success=True, room=True, object_kind='glass')
    try:
        assert env.model.geom('wall_front').id >= 0
        assert env.model.geom('table').id >= 0
        gid = env.model.geom('object_geom').id
        assert int(env.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        env.reset(seed=0)
        assert env.object_start_pos[0] < -2.0
        assert env.object_start_pos[2] == pytest.approx(0.15, abs=1e-3)
        assert env.base_pose[0] == pytest.approx(0.0, abs=0.05)  # did not dock at the bin
    finally:
        env.close()


def test_arm_lifts_clear_of_the_cube_after_the_place():
    from pickplace_rl_mobile.room_task import CarryRoute, PLACE_XY, _stage_env, run_carry
    env, ctrl = _stage_env(True, 'cube')
    try:
        rec = run_carry(env, ctrl, CarryRoute([PLACE_XY]), max_steps=1200, seed=0)
        assert rec['placed']
        gap = np.linalg.norm(env.data.site_xpos[ctrl.pinch_id] - env.real_object_pos)
        assert gap > 0.08  # gripper open and lifted off the cube
    finally:
        env.close()


def test_doorway_carry_returns_on_a_seed_that_used_to_stall_outside():
    from pickplace_rl_mobile.room_task import _stage_env, run_doorway
    env, ctrl = _stage_env(True, 'cube')
    try:
        rec = run_doorway(env, ctrl, seed=2)
        assert rec['placed'] and rec['went_out'] and rec['came_back']
        assert not rec['wall_hits']
    finally:
        env.close()
