"""critic_check: discounted returns inside episodes, and the summary over known steps."""
import importlib.util
import os

import numpy as np

_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'critic_check.py')
_spec = importlib.util.spec_from_file_location('critic_check', _path)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


def test_returns_stop_at_episode_ends_and_tail_is_unknown():
    rewards = np.array([1.0, 1.0, 1.0, 5.0, 5.0])
    dones = np.array([False, False, True, False, False])
    ret = cc.mc_returns(rewards, dones, 0.5)
    assert np.allclose(ret[:3], [1.75, 1.5, 1.0])  # 1+.5+.25, 1+.5, 1
    assert np.isnan(ret[3:]).all()


def test_summary_uses_only_known_steps():
    q = np.array([2.0, 2.0, 9.0])
    ret = np.array([1.0, 3.0, np.nan])
    s = cc.split_summary(q, ret)
    assert s['n'] == 2 and s['gap'] == 0.0 and s['q_mean'] == 2.0 and s['return_mean'] == 2.0
    assert cc.split_summary(q, np.full(3, np.nan)) == {'n': 0}
