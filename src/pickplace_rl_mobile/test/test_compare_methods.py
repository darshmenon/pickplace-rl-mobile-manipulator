"""Registry and suite wiring for modular method comparison (no MuJoCo rollouts)."""

import argparse

from pickplace_rl_mobile.methods import get_method, list_methods
from pickplace_rl_mobile.methods.base import EvalConfig, EpisodeRow, summarize
from pickplace_rl_mobile.compare_methods import SUITES


def test_registry_has_core_methods():
    names = {r['name'] for r in list_methods()}
    for need in ('wbc', 'soft_clone', 'soft_dagger', 'cube_clone', 'cube_dagger',
                 'dr_dagger', 'residual', 'hire', 'rlpd', 'zip'):
        assert need in names, need


def test_wbc_is_always_ready():
    m = get_method('wbc')
    assert m.ready()
    assert m.kind == 'wbc'


def test_missing_hire_and_rlpd_report_reason():
    hire = get_method('hire')
    rlpd = get_method('rlpd')
    assert not hire.ready()
    assert 'base_res' in hire.missing() or 'need' in hire.missing()
    assert not rlpd.ready()
    assert 'rlpd' in rlpd.missing().lower() or 'checkpoint' in rlpd.missing().lower()


def test_eval_config_axis_tags():
    assert EvalConfig(seeds=[1], cube_success=True, domain_rand=False).axis_tag() == 'cube+fixed'
    assert EvalConfig(seeds=[1], cube_success=False, domain_rand=True).axis_tag() == 'soft+dr'


def test_summarize_counts():
    rows = [
        EpisodeRow(1, True, 5, 100, False, 'wbc', 'cube+fixed'),
        EpisodeRow(2, False, 2, 400, True, 'wbc', 'cube+fixed'),
    ]
    s = summarize('wbc', 'cube+fixed', rows)
    assert s.success == 1 and s.n == 2 and s.rate == 0.5
    assert s.failures_by_phase.get('descend') == 1


def test_suites_reference_registered_methods():
    names = {r['name'] for r in list_methods()}
    for suite, spec in SUITES.items():
        for m in spec['methods']:
            assert m in names, f'{suite} references unknown method {m}'


def test_compare_methods_list_exits_zero():
    from pickplace_rl_mobile.compare_methods import main
    assert main(['--list']) == 0
