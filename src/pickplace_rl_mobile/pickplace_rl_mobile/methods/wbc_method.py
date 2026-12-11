"""Classical whole-body controller baseline."""

from __future__ import annotations

from pickplace_rl_mobile.methods.registry import register


@register
class WbcMethod:
    """Damped least-squares WBC (demonstrator and classical baseline)."""

    name = 'wbc'
    kind = 'wbc'
    trainable = False

    def __init__(self, **_):
        self._ctrl = None

    def ready(self) -> bool:
        return True

    def missing(self) -> str:
        return ''

    def act_factory(self, cfg):
        from pickplace_rl_mobile.wbc_baseline import WholeBodyController

        state = {'ctrl': None, 'env_id': None}

        def act(env, obs):
            del obs  # WBC reads MuJoCo state from the env
            eid = id(env)
            if state['ctrl'] is None or state['env_id'] != eid:
                state['ctrl'] = WholeBodyController(env, ee_site='pinch')
                state['env_id'] = eid
            if getattr(env, '_methods_wbc_reset', True):
                state['ctrl'].reset()
                env._methods_wbc_reset = False
            return state['ctrl'].act()

        return act

    def close(self) -> None:
        self._ctrl = None
