"""RLPD / Cal-QL-style offline-online fine-tune slot (scaffold).

Not a full port of RLPD or Cal-QL. Registered so compare_methods can list it and
skip until a checkpoint exists. Training should reuse demos in the replay buffer
with LayerNorm critics (RLPD) or calibrated CQL pretrain (Cal-QL).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from pickplace_rl_mobile.methods.registry import register


@register
class RlpdMethod:
    """Offline-online TQC checkpoint slot (RLPD/Cal-QL recipe, not implemented in-tree)."""

    name = 'rlpd'
    kind = 'rlpd'
    trainable = True

    def __init__(self, zip_path: Optional[str] = None, demos_path: Optional[str] = None, **_):
        self.zip_path = zip_path or 'rl_models/mujoco_rlpd/tqc_rlpd.zip'
        self.demos_path = demos_path or 'demos/wbc_cube_v1.npz'
        self._actor = self._venv = None

    def ready(self) -> bool:
        return os.path.isfile(self.zip_path) and os.path.isfile(self.demos_path)

    def missing(self) -> str:
        if self.ready():
            return ''
        return ('no rlpd checkpoint yet; implement train with 50/50 demo/online batches '
                f'and save to {self.zip_path}')

    def _load(self, cfg):
        if self._actor is not None:
            return
        import functools
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from pickplace_rl_mobile.bc_finetune import _make_env, build_model, load_demos

        make_one = functools.partial(_make_env, cfg.cube_success, False)
        self._venv = VecNormalize(
            make_vec_env(make_one, n_envs=1, vec_env_cls=DummyVecEnv),
            norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = build_model(self._venv, load_demos(self.demos_path))
        model.set_parameters(self.zip_path)
        self._actor = model.policy.actor.eval()

    def act_factory(self, cfg):
        self._load(cfg)
        actor, venv = self._actor, self._venv

        def act(env, obs):
            del env
            o = venv.normalize_obs(obs[None]).astype(np.float32)
            with torch.no_grad():
                a = actor(torch.as_tensor(o), deterministic=True).numpy()[0]
            return np.clip(a, -1.0, 1.0)

        return act

    def close(self) -> None:
        if self._venv is not None:
            self._venv.close()
        self._venv = self._actor = None
