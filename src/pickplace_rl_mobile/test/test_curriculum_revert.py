"""The MuJoCo curriculum drops back a stage on a bad eval unless revert is off."""

from types import SimpleNamespace

import pytest

pytest.importorskip('mujoco')
pytest.importorskip('torch')
import torch._dynamo  # noqa: F401, E402  (must precede the sb3 imports)
pytest.importorskip('stable_baselines3')

from pickplace_rl_mobile.train_mujoco import CurriculumCallback  # noqa: E402


class Venv:
    def __init__(self):
        self.calls = []

    def env_method(self, name, stage):
        self.calls.append((name, stage))


def step(revert, stage, reward):
    ev = SimpleNamespace(n_calls=10, eval_freq=10, last_mean_reward=reward)
    cb = CurriculumCallback(ev, Venv(), Venv(), stage, revert=revert)
    assert cb._on_step() is True
    return cb.current_stage


def test_default_still_reverts_on_a_bad_eval():
    assert step(True, 2, -1695.0) == 1


def test_no_revert_stays_and_can_still_advance():
    assert step(False, 2, -1695.0) == 2
    assert step(False, 1, 408.0) == 2
    assert step(False, 2, 130.0) == 3
