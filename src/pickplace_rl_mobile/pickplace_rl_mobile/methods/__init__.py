"""Modular policy methods for head-to-head MuJoCo comparison.

Register a Method, then score it with the shared eval harness:

  python3 -m pickplace_rl_mobile.compare_methods --suite cube-smoke --seeds 10
  python3 -m pickplace_rl_mobile.compare_methods --list
"""

from pickplace_rl_mobile.methods.base import EvalConfig, EpisodeRow, Method, MethodSummary
from pickplace_rl_mobile.methods.registry import REGISTRY, get_method, list_methods, register

# Side-effect imports: each module registers itself.
from pickplace_rl_mobile.methods import (  # noqa: F401
    clone_method,
    hierarchical_residual,
    residual_method,
    rlpd_method,
    wbc_method,
)

__all__ = [
    'EvalConfig',
    'EpisodeRow',
    'Method',
    'MethodSummary',
    'REGISTRY',
    'get_method',
    'list_methods',
    'register',
]
