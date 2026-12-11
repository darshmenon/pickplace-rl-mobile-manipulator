"""Shared episode loop for every Method."""

from __future__ import annotations

from typing import List

import numpy as np

from pickplace_rl_mobile.methods.base import EpisodeRow, EvalConfig, Method, summarize
from pickplace_rl_mobile.pickplace_env_mujoco import PickPlaceEnvMuJoCo


def make_env(cfg: EvalConfig) -> PickPlaceEnvMuJoCo:
    return PickPlaceEnvMuJoCo(
        enable_assist=False, whole_body=True, curriculum_stage=0, ee_site='pinch',
        cube_success=cfg.cube_success, enable_domain_randomization=cfg.domain_rand)


def run_method(method: Method, cfg: EvalConfig) -> List[EpisodeRow]:
    if not method.ready():
        raise RuntimeError(f'{method.name} not ready: {method.missing()}')
    env = make_env(cfg)
    act = method.act_factory(cfg)
    rows: List[EpisodeRow] = []
    axis = cfg.axis_tag()
    try:
        for seed in cfg.seeds:
            obs, _ = env.reset(seed=int(seed))
            env._methods_wbc_reset = True  # WBC re-inits once per episode
            done, n, info = False, 0, {}
            while not done and n < cfg.max_steps:
                a = np.asarray(act(env, obs), dtype=np.float32)
                obs, _, term, trunc, info = env.step(np.clip(a, -1.0, 1.0))
                done, n = term or trunc, n + 1
            rows.append(EpisodeRow(
                seed=int(seed), ok=bool(info.get('is_success')),
                phase=int(info.get('max_phase', 0)), steps=n,
                timeout=n >= cfg.max_steps, method=method.name, axis=axis))
    finally:
        method.close()
        env.close()
    return rows


def score_method(method: Method, cfg: EvalConfig):
    rows = run_method(method, cfg)
    return summarize(method.name, cfg.axis_tag(), rows), rows
