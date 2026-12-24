"""Shared types for modular method comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Protocol, Sequence


PHASES = {0: 'approach', 1: 'pre-grasp', 2: 'descend', 3: 'grasp', 4: 'lift', 5: 'place'}


@dataclass
class EvalConfig:
    """One shared scoring protocol for every method."""

    seeds: Sequence[int]
    max_steps: int = 400
    cube_success: bool = True
    domain_rand: bool = False
    label: str = ''

    def axis_tag(self) -> str:
        rule = 'cube' if self.cube_success else 'soft'
        rand = 'dr' if self.domain_rand else 'fixed'
        return f'{rule}+{rand}'


@dataclass
class EpisodeRow:
    seed: int
    ok: bool
    phase: int
    steps: int
    timeout: bool
    method: str = ''
    axis: str = ''

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MethodSummary:
    method: str
    axis: str
    n: int
    success: int
    rate: float
    mean_steps_ok: float
    failures_by_phase: Dict[str, int] = field(default_factory=dict)
    note: str = ''

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Method(Protocol):
    """Pluggable controller/policy. Eval never trains; train lives on the Method if present."""

    name: str
    kind: str  # wbc | clone | dagger | residual | hire | rlpd | ...
    trainable: bool

    def ready(self) -> bool:
        """True if checkpoints/demos exist and this method can be scored now."""

    def missing(self) -> str:
        """Human reason when ready() is False."""

    def act_factory(self, cfg: EvalConfig) -> Callable[[Any, Any], Any]:
        """Return act(env, obs) -> action in [-1, 1]^9. May close over loaded weights."""

    def close(self) -> None:
        ...


def summarize(method_name: str, axis: str, rows: List[EpisodeRow],
              note: str = '') -> MethodSummary:
    ok = [r for r in rows if r.ok]
    bad = [r for r in rows if not r.ok]
    by_phase: Dict[str, int] = {}
    for r in bad:
        key = PHASES.get(r.phase, str(r.phase))
        by_phase[key] = by_phase.get(key, 0) + 1
    mean_ok = float(sum(r.steps for r in ok) / len(ok)) if ok else float('nan')
    return MethodSummary(
        method=method_name, axis=axis, n=len(rows), success=len(ok),
        rate=(len(ok) / len(rows)) if rows else 0.0, mean_steps_ok=mean_ok,
        failures_by_phase=by_phase, note=note,
    )
