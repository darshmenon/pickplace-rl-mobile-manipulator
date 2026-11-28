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


def test_default_task_is_unchanged():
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
