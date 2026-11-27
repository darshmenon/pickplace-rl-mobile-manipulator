"""Failure report and per-seed CSV. No policy rollouts."""

import csv

from pickplace_rl_mobile.failure_benchmark import report, write_per_seed

ROWS = [dict(seed=5000, ok=True, phase=5, steps=120, timeout=False),
        dict(seed=5001, ok=False, phase=2, steps=400, timeout=True)]


def test_report_names_the_policy_it_scored():
    text = report(ROWS, 'tqc_dagger_2.zip')
    assert text.startswith('tqc_dagger_2.zip on 2 held-out seeds')
    assert '| descend | 1 |' in text
    assert text.endswith('Failed seeds: 5001')


def test_per_seed_csv_has_one_row_per_seed(tmp_path):
    path = tmp_path / 'seeds.csv'
    write_per_seed(ROWS, path)
    with open(path) as f:
        out = list(csv.DictReader(f))
    assert [r['seed'] for r in out] == ['5000', '5001']
    assert out[1] == dict(seed='5001', success='0', furthest_phase='descend', steps='400',
                          timeout='1')
