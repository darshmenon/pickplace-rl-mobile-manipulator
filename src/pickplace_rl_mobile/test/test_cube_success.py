"""cube_success: the target is on the platform and only a resting cube there counts."""

import numpy as np
import pytest

pytest.importorskip('mujoco')

from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo  # noqa: E402


def make(cube_success):
    env = PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                             ee_site='pinch', cube_success=cube_success)
    env.reset(seed=100)
    return env


def judge(env, positions, gripper=0.0):
    env._release_steps, env._release_obj = 0, np.array(positions[0], dtype=float)
    for pos in positions[1:]:
        env.real_object_pos = np.array(pos, dtype=float)
        placed, over = env._judge_resting_cube(gripper)
        if over:
            return placed
    return None


def test_default_task_judges_the_cube_on_the_platform():
    env = make(True)
    assert env.cube_success
    assert np.allclose(env.target_pos, [0.6, 0.18, 0.15])


def test_soft_success_keeps_the_off_platform_target():
    assert np.allclose(make(False).target_pos, [0.6, 0.5, 0.15])


def test_target_lies_on_the_platform():
    env = make(True)
    platform = env.model.geom('platform')
    centre, half = env.model.geom_pos[platform.id][:2], env.model.geom_size[platform.id][:2]
    assert np.all(np.abs(env.target_pos[:2] - centre) < half - 0.0325)


def test_resting_cube_at_the_target_counts():
    env = make(True)
    rest = [0.6, 0.18, 0.1325]
    assert judge(env, [rest, rest]) is True


def test_cube_in_the_air_moving_far_or_gripped_does_not_count():
    env = make(True)
    held = [0.6, 0.18, 0.2]
    assert judge(env, [held, held]) is False
    assert judge(env, [[0.6, 0.18 + 0.01 * i, 0.1325] for i in range(20)]) is False
    dropped_early = [0.6, 0.02, 0.1325]
    assert judge(env, [dropped_early, dropped_early]) is False
    rest = [0.6, 0.18, 0.1325]
    assert judge(env, [rest, rest], gripper=0.3) is False
    fallen_beside_the_target = [0.6, 0.27, 0.0325]  # within 10 cm, but past the platform edge
    assert judge(env, [fallen_beside_the_target, fallen_beside_the_target]) is False


def test_a_leaning_cube_9mm_high_passes_without_the_tilt_limit_and_fails_with_it():
    # the level 1e flag-only runs: cube about 10 mm up, inside the target, resting on a wall
    env = make(True)
    rest = [0.6, 0.18, 0.1325]
    lean = [0.6, 0.18, 0.1325 + 0.009]
    lean_mat = np.array([[1, 0, 0], [0, np.cos(0.6), -np.sin(0.6)],
                         [0, np.sin(0.6), np.cos(0.6)]]).ravel()
    flat_mat = np.eye(3).ravel()
    env.max_tilt_deg = None
    assert judge(env, [lean, lean]) is True  # the old judge cannot tell
    env.max_tilt_deg = 10.0
    env.data.xmat[env._object_body_id] = lean_mat
    assert judge(env, [lean, lean]) is False
    env.data.xmat[env._object_body_id] = flat_mat  # clean control, same limit
    assert judge(env, [rest, rest]) is True
    assert judge(env, [lean, lean]) is True  # raised but flat is still within the height limit


def test_the_cube_distance_cap_ends_the_episode_and_can_be_raised():
    env = make(True)
    assert env.max_obj_dist == 1.5
    env.real_object_pos = np.array([0.6, 0.0, 0.1325])
    env.base_pose = np.array([-1.0, 0.0, 0.0])  # 1.6 m behind the cube
    assert env.compute_reward() == (-500.0, True)
    env.max_obj_dist = 2.0
    assert env.compute_reward() != (-500.0, True)
