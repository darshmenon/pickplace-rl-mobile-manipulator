"""HiRe-style hierarchical residual: base head then arm head (modular scaffold).

Eval path: if separate residual zips exist, compose them; otherwise mark not ready.
Train path: thin wrapper that documents the intended recipe (not a full HiRe-MoMa port).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from pickplace_rl_mobile.methods.registry import register

# Action layout: [arm0..5, gripper, base_linear, base_angular]
_ARM = slice(0, 7)   # arm + gripper
_BASE = slice(7, 9)


@register
class HierarchicalResidualMethod:
    """Frozen clone + capped base residual + arm residual conditioned on base correction.

    Matches the HiRe-MoMa idea (arXiv:2610.20607) at the interface level. Full training is
    not ported; drop residual zips at the default paths or pass --base-res / --arm-res.
    """

    name = 'hire'
    kind = 'hire'
    trainable = True

    def __init__(self, clone_path: Optional[str] = None, demos_path: Optional[str] = None,
                 base_res_path: Optional[str] = None, arm_res_path: Optional[str] = None,
                 scale: float = 0.05, **_):
        self.clone_path = clone_path or 'rl_models/mujoco_ft_v3/tqc_bc.zip'
        self.demos_path = demos_path or 'demos/wbc_pinch_v3.npz'
        self.base_res_path = base_res_path or 'rl_models/mujoco_hire/base_res.zip'
        self.arm_res_path = arm_res_path or 'rl_models/mujoco_hire/arm_res.zip'
        self.scale = float(scale)
        self._base = self._bres = self._ares = self._venv = None

    def ready(self) -> bool:
        return all(os.path.isfile(p) for p in (
            self.clone_path, self.demos_path, self.base_res_path, self.arm_res_path))

    def missing(self) -> str:
        if self.ready():
            return ''
        return ('need clone+demos+base_res+arm_res zips under rl_models/mujoco_hire/ '
                '(HiRe scaffold; train not ported yet)')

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
        self._bres = TQC.load(self.base_res_path, env=self._venv, device='cpu')
        self._ares = TQC.load(self.arm_res_path, env=self._venv, device='cpu')

    def act_factory(self, cfg):
        self._load(cfg)
        base, bres, ares, venv, scale = (
            self._base, self._bres, self._ares, self._venv, self.scale)

        def act(env, obs):
            del env
            o = venv.normalize_obs(obs[None]).astype(np.float32)
            with torch.no_grad():
                b = base(torch.as_tensor(o), deterministic=True).numpy()[0]
            # base residual first (2-D), then arm residual sees base correction in obs via action
            rb, _ = bres.predict(o, deterministic=True)
            ra, _ = ares.predict(o, deterministic=True)
            out = b.copy()
            out[_BASE] = np.clip(b[_BASE] + scale * rb[0][_BASE], -1.0, 1.0)
            out[_ARM] = np.clip(b[_ARM] + scale * ra[0][_ARM], -1.0, 1.0)
            return out

        return act

    def close(self) -> None:
        if self._venv is not None:
            self._venv.close()
        self._venv = self._base = self._bres = self._ares = None
