"""Helpers of the mobile task: bin judge, drive command, cameras. Needs MuJoCo and the assets."""

import numpy as np
import pytest

pytest.importorskip('mujoco')

from pickplace_rl_mobile import mobile_task as mt  # noqa: E402


def test_cube_flat_in_the_middle_of_the_bin_counts():
    assert mt.in_bin([0.6, 0.18, mt.REST_Z], np.array([0.6, 0.18]))


def test_cube_on_a_wall_or_tilted_up_does_not_count():
    assert not mt.in_bin([0.6 + mt.BIN_HALF, 0.18, mt.REST_Z], np.array([0.6, 0.18]))
    assert not mt.in_bin([0.6, 0.18, mt.REST_Z + 0.03], np.array([0.6, 0.18]))


def test_cube_just_outside_the_floor_limit_does_not_count():
    limit = mt.BIN_HALF - 0.0325
    assert mt.in_bin([0.6 + limit - 0.001, 0.18, mt.REST_Z], np.array([0.6, 0.18]))
    assert not mt.in_bin([0.6 + limit + 0.005, 0.18, mt.REST_Z], np.array([0.6, 0.18]))


def test_drive_stops_at_the_goal_and_slows_near_it():
    assert mt.drive_command((0.5, 0.0, 0.0), 0.5)[2]
    far = mt.drive_command((0.0, 0.0, 0.0), 1.0)
    near = mt.drive_command((0.9, 0.0, 0.0), 1.0)
    assert not far[2] and not near[2]
    assert far[0] == pytest.approx(0.25) and near[0] < far[0]


def test_drive_steers_back_to_the_line():
    _, angular, _ = mt.drive_command((0.0, 0.2, 0.0), 1.0)
    assert angular < 0  # off to the left, turn right


def test_camera_quaternion_looks_at_the_target():
    pos, target = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    mat = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(mat, mt._look_at_quat(pos, target, [0, 0, 1]))
    look = -mat.reshape(3, 3)[:, 2]  # cameras look along -z
    want = (target - pos) / np.linalg.norm(target - pos)
    assert np.allclose(look, want, atol=1e-6)


def test_model_has_both_cameras_and_a_shifted_platform():
    model = mt.build_model(0.5, with_bin=True)
    assert model.camera('base_cam').id >= 0 and model.camera('wrist_cam').id >= 0
    assert model.geom('platform').pos[0] == pytest.approx(mt.CUBE_X + 0.5)
    assert model.geom('bin_wall_3').id >= 0


def test_mujoco_rgbd_render_shapes():
    import mujoco
    model = mt.build_model(0.0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    try:
        rgb, depth = mt.render_rgbd(model, data, 'base_cam', width=32, height=24)
    except mujoco.FatalError as e:  # headless runner (CI) with no OpenGL context
        pytest.skip(f'no OpenGL context for MuJoCo rendering: {str(e)[:60]}')
    assert rgb.shape == (24, 32, 3) and rgb.dtype == np.uint8
    assert depth.shape == (24, 32) and depth.dtype == np.float32
    assert np.isfinite(depth).any() and depth.max() > depth.min()


def test_target_height_option_moves_only_the_release_height():
    default = mt.MobilePickEnv(0.0, with_bin=True)
    low = mt.MobilePickEnv(0.0, with_bin=True, target_z=0.1375)
    for env in (default, low):
        env.reset(seed=1)
    assert low.target_pos[2] == pytest.approx(0.1375)
    assert np.allclose(low.target_pos[:2], default.target_pos[:2])
    assert default.target_pos[2] == pytest.approx(0.15)


def test_cube_tilt_is_zero_flat_and_45_on_an_edge():
    from pickplace_rl_mobile.mobile_task import cube_tilt_deg
    assert cube_tilt_deg(np.eye(3).ravel()) == 0.0
    c = np.cos(np.pi / 4)
    edge = np.array([[1, 0, 0], [0, c, -c], [0, c, c]])
    assert abs(cube_tilt_deg(edge.ravel()) - 45.0) < 1e-6
    yawed = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert cube_tilt_deg(yawed.ravel()) == 0.0
