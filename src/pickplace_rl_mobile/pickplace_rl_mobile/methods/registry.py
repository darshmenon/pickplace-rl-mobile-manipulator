"""Global method registry."""

from __future__ import annotations

from typing import Dict, List, Type

from pickplace_rl_mobile.methods.base import Method

REGISTRY: Dict[str, Type] = {}


def register(cls):
    """Class decorator: register a Method implementation under cls.name."""
    name = getattr(cls, 'name', None)
    if not name:
        raise ValueError(f'{cls} needs a class attribute name=...')
    REGISTRY[name] = cls
    return cls


def get_method(name: str, **kwargs) -> Method:
    if name not in REGISTRY:
        known = ', '.join(sorted(REGISTRY)) or '(empty)'
        raise KeyError(f'unknown method {name!r}; known: {known}')
    return REGISTRY[name](**kwargs)


def list_methods() -> List[dict]:
    rows = []
    for name, cls in sorted(REGISTRY.items()):
        rows.append(dict(
            name=name,
            kind=getattr(cls, 'kind', '?'),
            trainable=bool(getattr(cls, 'trainable', False)),
            doc=(cls.__doc__ or '').strip().splitlines()[0] if cls.__doc__ else '',
        ))
    return rows
