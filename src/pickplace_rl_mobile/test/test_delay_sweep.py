import numpy as np
import pytest

from pickplace_rl_mobile.delay_sweep import DelayLine, true_pose_ok


def test_delay_line_returns_each_action_after_the_delay_and_idles_first():
    idle = np.zeros(2)
    line = DelayLine(2, idle)
    outs = [line(np.array([i, i])) for i in range(1, 5)]
    assert [o[0] for o in outs] == [0, 0, 1, 2]


def test_zero_delay_passes_actions_straight_through_and_negative_is_refused():
    line = DelayLine(0, np.zeros(2))
    assert np.array_equal(line(np.array([3.0, 4.0])), [3.0, 4.0])
    with pytest.raises(ValueError):
        DelayLine(-1, np.zeros(2))


def test_true_pose_needs_flat_and_over_the_target():
    start, target = [0.6, 0.0, 0.13], [0.6, 0.18, 0.13]
    assert true_pose_ok([0.61, 0.17, 0.13], start, target)
    assert not true_pose_ok([0.61, 0.17, 0.145], start, target)   # lifted or leaning
    assert not true_pose_ok([0.61, 0.30, 0.13], start, target)    # off target
