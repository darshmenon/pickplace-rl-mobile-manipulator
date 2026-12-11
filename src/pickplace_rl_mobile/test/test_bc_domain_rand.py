"""The DAgger/eval helpers accept the domain randomisation switch."""
import inspect

from pickplace_rl_mobile import bc_finetune


def test_domain_rand_reaches_env_builders():
    for fn in (bc_finetune._make_env, bc_finetune.dagger, bc_finetune.evaluate):
        assert 'domain_rand' in inspect.signature(fn).parameters


def test_make_env_turns_randomisation_on():
    env = bc_finetune._make_env(domain_rand=True)
    assert env.unwrapped.enable_domain_randomization
    assert not bc_finetune._make_env().unwrapped.enable_domain_randomization


def test_dagger_can_skip_unreachable_cubes():
    assert 'max_cube_x' in inspect.signature(bc_finetune.dagger).parameters
