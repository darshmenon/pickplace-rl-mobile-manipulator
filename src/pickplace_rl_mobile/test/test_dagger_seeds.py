"""Corner-weighted DAgger seed picking. No sim."""

import numpy as np

from pickplace_rl_mobile.bc_finetune import in_corner, pick_seeds


def test_corner_flag_matches_the_env_start_sampler():
    # seeds 6014 and 6022 etc: recompute the cube start the way PickPlaceEnvBase.reset does
    for seed in range(7000, 7040):
        rng = np.random.default_rng(seed)
        x, y = 0.6 + rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)
        assert in_corner(seed) == (x >= 0.612 and abs(y) >= 0.018)


def test_pick_seeds_hits_the_requested_corner_share():
    seeds = pick_seeds(40000, 32, 0.5)
    assert len(seeds) == len(set(seeds)) == 32
    assert sum(in_corner(s) for s in seeds) == 16
    assert all(40000 <= s < 41000 for s in seeds)


def test_zero_corner_share_gives_no_corner_seeds():
    assert not any(in_corner(s) for s in pick_seeds(40000, 16, 0.0))


def test_corner_region_is_a_minority_of_plain_seeds():
    share = np.mean([in_corner(s) for s in range(20000, 22000)])
    assert 0.10 < share < 0.20
