import hashlib
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'rescore.py')
spec = importlib.util.spec_from_file_location('rescore', _PATH)
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def make_run(tmp_path, n_in=3, seeds=range(10, 15), rule='rule text'):
    (tmp_path / 'PASS_RULE.md').write_text(rule)
    digest = hashlib.sha256(rule.encode()).hexdigest()
    (tmp_path / 'PASS_RULE.sha256').write_text(f'{digest}  PASS_RULE.md\n')
    lines = [json.dumps(dict(seed=s, distance=0.0, in_bin=i < n_in, env_success=True))
             for i, s in enumerate(seeds)]
    (tmp_path / 'results.jsonl').write_text('\n'.join(lines) + '\nDONE\n')
    return str(tmp_path)


def run(path, need=3):
    return rs.main([path, '--distance', '0', '--need', str(need), '--seeds', '10-14'])


def test_pass_and_fail_use_the_true_pose_not_the_env_flag(tmp_path):
    path = make_run(tmp_path, n_in=3)
    assert run(path, need=3) == 0 and run(path, need=4) == 1


def test_changed_rule_is_refused_even_when_the_numbers_would_pass(tmp_path):
    path = make_run(tmp_path)
    (tmp_path / 'PASS_RULE.md').write_text('rule text, edited after the fact')
    assert run(path) == 2


def test_missing_repeated_or_foreign_seeds_cannot_be_scored(tmp_path):
    assert run(make_run(tmp_path, seeds=[10, 11, 12, 13])) == 2
    tmp2 = tmp_path / 'b'
    tmp2.mkdir()
    assert run(make_run(tmp2, seeds=[10, 11, 12, 13, 13])) == 2
    tmp3 = tmp_path / 'c'
    tmp3.mkdir()
    assert run(make_run(tmp3, seeds=[10, 11, 12, 13, 99])) == 2


def test_real_level1e_run_still_scores_the_same(tmp_path):
    real = '/home/asimov/pickplace-reach-run/level1e'
    if not os.path.isdir(real):
        pytest.skip('local run folder not present')
    assert rs.main([real, '--distance', '0', '--need', '16', '--seeds', '500-519']) == 1


def test_rule_named_RULE_md_is_checked_against_RULE_sha256(tmp_path):
    (tmp_path / 'RULE.md').write_text('later rule text')
    digest = hashlib.sha256(b'later rule text').hexdigest()
    (tmp_path / 'RULE.sha256').write_text(f'{digest}  RULE.md\n')
    assert rs.check_hash(str(tmp_path)) is None
    (tmp_path / 'RULE.md').write_text('edited after the fact')
    assert 'changed after it was hashed' in rs.check_hash(str(tmp_path))
    assert 'cannot check' in rs.check_hash(str(tmp_path / 'nowhere'))
