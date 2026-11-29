"""Per-episode pad friction scales for demo collection. No sim."""
import numpy as np

from pickplace_rl_mobile.collect_demos import pad_scale

import pytest


def test_no_range_leaves_the_pads_alone():
    assert pad_scale(1000, None) == 1.0


def test_scales_repeat_per_seed_and_stay_in_range():
    a = [pad_scale(s, (0.5, 2.5)) for s in range(1000, 1200)]
    assert a == [pad_scale(s, (0.5, 2.5)) for s in range(1000, 1200)]
    assert min(a) >= 0.5 and max(a) <= 2.5 and len(set(a)) == len(a)
    # log-uniform: about as many below the geometric middle as above it
    assert 70 < sum(s < np.sqrt(0.5 * 2.5) for s in a) < 130


def test_scale_does_not_use_the_action_noise_stream():
    first = np.random.default_rng(1000).normal(size=3)
    pad_scale(1000, (0.5, 2.5))
    assert np.array_equal(first, np.random.default_rng(1000).normal(size=3))
    assert pad_scale(1000, (2.0, 2.0)) == pytest.approx(2.0)


@pytest.mark.parametrize('bad', [(0.0, 2.0), (2.0, 0.5), (1.0, float('inf'))])
def test_bad_ranges_are_refused(bad):
    with pytest.raises(ValueError):
        pad_scale(1000, bad)
