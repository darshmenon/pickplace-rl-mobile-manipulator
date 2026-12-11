"""Frozen TQC actor from BC or DAgger zip (shared loader)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from pickplace_rl_mobile.methods.registry import register


def _default(path: Optional[str], *candidates: str) -> Optional[str]:
    if path and os.path.isfile(path):
        return path
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return path


class _CloneBase:
    trainable = False
    kind = 'clone'

    def __init__(self, zip_path: Optional[str] = None, demos_path: Optional[str] = None,
                 name: Optional[str] = None, **_):
        if name:
            self.name = name
        self.zip_path = zip_path or self.default_zip
        self.demos_path = demos_path or self.default_demos
        self._actor = None
        self._venv = None

    @property
    def default_zip(self) -> str:
        return ''

    @property
    def default_demos(self) -> str:
        return 'demos/wbc_pinch_v3.npz'

    def ready(self) -> bool:
        return bool(self.zip_path and os.path.isfile(self.zip_path)
                    and self.demos_path and os.path.isfile(self.demos_path))

    def missing(self) -> str:
        miss = []
        if not self.zip_path or not os.path.isfile(self.zip_path):
            miss.append(f'zip={self.zip_path!r}')
        if not self.demos_path or not os.path.isfile(self.demos_path):
            miss.append(f'demos={self.demos_path!r}')
        return 'missing ' + ', '.join(miss)

    def _load(self, cfg):
        if self._actor is not None:
            return
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from pickplace_rl_mobile.bc_finetune import _make_env, build_model, load_demos
        import functools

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
            o = venv.normalize_obs(obs[None]).astype(np.float32)
            with torch.no_grad():
                a = actor(torch.as_tensor(o), deterministic=True).numpy()[0]
            return np.clip(a, -1.0, 1.0)

        return act

    def close(self) -> None:
        if self._venv is not None:
            self._venv.close()
        self._venv = None
        self._actor = None


@register
class SoftCloneMethod(_CloneBase):
    """BC clone trained on the soft (gripper) task."""

    name = 'soft_clone'
    kind = 'clone'
    default_zip = 'rl_models/mujoco_ft_v3/tqc_bc.zip'
    default_demos = 'demos/wbc_pinch_v3.npz'


@register
class SoftDaggerMethod(_CloneBase):
    """DAgger round 2 on the soft task."""

    name = 'soft_dagger'
    kind = 'dagger'
    default_zip = 'rl_models/mujoco_dag2/tqc_dagger_2.zip'
    default_demos = 'demos/wbc_pinch_v3.npz'


@register
class SoftDag4Method(_CloneBase):
    """Close-weighted DAgger (dag4) on the soft task."""

    name = 'soft_dag4'
    kind = 'dagger'
    default_zip = 'rl_models/mujoco_dag4/tqc_dagger.zip'
    default_demos = 'demos/wbc_pinch_v3.npz'


@register
class CubeCloneMethod(_CloneBase):
    """BC clone on the cube-judged task (default success rule)."""

    name = 'cube_clone'
    kind = 'clone'
    default_zip = 'rl_models/mujoco_cube_v1/tqc_bc.zip'
    default_demos = 'demos/wbc_cube_v1.npz'


@register
class CubeDaggerMethod(_CloneBase):
    """DAgger on the cube-judged task (longer BC then one round)."""

    name = 'cube_dagger'
    kind = 'dagger'
    default_zip = 'rl_models/mujoco_cube_dag4/tqc_dagger_0.zip'
    default_demos = 'demos/wbc_cube_v1.npz'


@register
class DrDaggerMethod(_CloneBase):
    """DAgger trained with domain randomisation (dr_dag5)."""

    name = 'dr_dagger'
    kind = 'dagger'
    default_zip = 'rl_models/mujoco_dr_dag5/tqc_dagger_0.zip'
    default_demos = 'demos/wbc_pinch_v3.npz'


@register
class ZipMethod(_CloneBase):
    """Generic zip+demos loader: pass --method zip --zip PATH --demos PATH."""

    name = 'zip'
    kind = 'clone'
    default_zip = ''
    default_demos = ''
