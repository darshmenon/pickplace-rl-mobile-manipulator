"""The domain randomiser's friction, mass and gravity draws must reach the MuJoCo model."""

import numpy as np
import pytest

pytest.importorskip('mujoco')

from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo  # noqa: E402


def make(randomise=True):
    return PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                              ee_site='pinch', enable_domain_randomization=randomise)


def physics(env):
    g = env._object_geoms
    return (env.model.geom_friction[g, 0].copy(), float(env.model.body_mass[env._object_body_id]),
            float(env.model.opt.gravity[2]))


def test_draws_reach_the_model_and_are_applied_to_the_nominal_values():
    env = make()
    env.randomizer.set_difficulty(1.0)
    seen = set()
    for seed in range(6):
        env.reset(seed=seed)
        fr, mass, grav = physics(env)
        params = env.randomizer.get_episode_params()
        assert np.allclose(fr, env._nominal_friction[:, 0] * params['friction'])
        assert mass == pytest.approx(max(0.2 * env._nominal_mass,
                                         env._nominal_mass + params['mass_noise']))
        assert grav == pytest.approx(env._nominal_gravity[2] - params['gravity_noise'])
        seen.add((round(float(fr[0]), 6), round(mass, 6), round(grav, 6)))
    assert len(seen) == 6  # every episode drew different physics


def test_same_seed_gives_the_same_physics():
    env = make()
    env.randomizer.set_difficulty(1.0)
    env.reset(seed=3)
    first = physics(env)
    env.reset(seed=3)
    again = physics(env)
    assert np.array_equal(first[0], again[0]) and first[1:] == again[1:]


def test_difficulty_zero_restores_the_nominal_model():
    env = make()
    env.randomizer.set_difficulty(1.0)
    env.reset(seed=1)
    env.randomizer.set_difficulty(0.0)
    env.reset(seed=1)
    fr, mass, grav = physics(env)
    assert np.allclose(fr, env._nominal_friction[:, 0])
    assert mass == pytest.approx(env._nominal_mass)
    assert grav == pytest.approx(env._nominal_gravity[2])


def test_without_the_randomiser_the_model_is_untouched():
    env = make(False)
    before = physics(env)
    env.reset(seed=2)
    after = physics(env)
    assert np.array_equal(before[0], after[0]) and before[1:] == after[1:]
