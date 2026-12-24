"""Monolithic residual on a frozen clone (documented negative result path)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from pickplace_rl_mobile.methods.registry import register


@register
class ResidualMethod:
    """Clone + scaled residual zip. Collapse is expected without Cal-QL / hierarchy."""

    name = 'residual'
    kind = 'residual'
    trainable = True  # train via residual_finetune.py

    def __init__(self, zip_path: Optional[str] = None, clone_path: Optional[str] = None,
                 demos_path: Optional[str] = None, scale: float = 0.02, **_):
        self.zip_path = zip_path or 'rl_models/mujoco_res9/res_best.zip'
        self.clone_path = clone_path or 'rl_models/mujoco_ft_v3/tqc_bc.zip'
        self.demos_path = demos_path or 'demos/wbc_pinch_v3.npz'
        self.scale = float(scale)
        self._base = None
        self._res = None
        self._venv = None

    def ready(self) -> bool:
        return all(os.path.isfile(p) for p in (self.zip_path, self.clone_path, self.demos_path))

    def missing(self) -> str:
        paths = (self.zip_path, self.clone_path, self.demos_path)
        miss = [p for p in paths if not os.path.isfile(p)]
        return f'missing {miss}' if miss else ''

    def _load(self, cfg):
        if self._base is not None:
            return
        import functools
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from sb3_contrib import TQC
        from pickplace_rl_mobile.bc_finetune import _make_env, build_model, load_demos

        make_one = functools.partial(_make_env, cfg.cube_success, False)
        self._venv = VecNormalize(
            make_vec_env(make_one, n_envs=1, vec_env_cls=DummyVecEnv),
            norm_obs=True, norm_reward=False, clip_obs=10.0)
        clone = build_model(self._venv, load_demos(self.demos_path))
        clone.set_parameters(self.clone_path)
        self._base = clone.policy.actor.eval()
        # residual is a separate TQC; only the actor is used at eval
        self._res = TQC.load(self.zip_path, env=self._venv, device='cpu')

    def act_factory(self, cfg):
        self._load(cfg)
        base, res, venv, scale = self._base, self._res, self._venv, self.scale

        def act(env, obs):
            del env
            o = venv.normalize_obs(obs[None]).astype(np.float32)
            with torch.no_grad():
                b = base(torch.as_tensor(o), deterministic=True).numpy()[0]
            r, _ = res.predict(o, deterministic=True)
            return np.clip(b + scale * r[0], -1.0, 1.0)

        return act

    def close(self) -> None:
        if self._venv is not None:
            self._venv.close()
        self._venv = self._base = self._res = None
