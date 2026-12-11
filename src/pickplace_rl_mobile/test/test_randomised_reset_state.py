import numpy as np

from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo


def _env(dr):
    return PickPlaceEnvMuJoCo(enable_assist=False, whole_body=True, curriculum_stage=0,
                              ee_site='pinch', enable_domain_randomization=dr)


def test_set_const_keeps_the_simulation_state():
    env = _env(True)
    env.reset(seed=9000)
    d = env.data
    qpos, qvel = d.qpos.copy(), d.qvel.copy()
    env._set_const_keep_state()
    assert np.array_equal(d.qpos, qpos)
    assert np.array_equal(d.qvel, qvel)


def test_wbc_still_picks_in_the_randomised_env_with_neutral_draws():
    """Before the fix the reset overwrote qpos, and the whole body controller stalled at the
    grasp in every randomised episode (0 of 20) while it passed 20 of 20 without randomisation."""
    from pickplace_rl_mobile.wbc_baseline import WholeBodyController, run_episode
    env = _env(True)
    for name in [n for n in dir(env.randomizer.config) if n.startswith('randomize_')]:
        setattr(env.randomizer.config, name, False)
    ctrl = WholeBodyController(env, ee_site='pinch')
    assert run_episode(env, ctrl, 9000, max_steps=400)['success']
