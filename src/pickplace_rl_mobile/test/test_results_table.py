import hashlib
import importlib.util
import json
import os

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'results_table.py')
spec = importlib.util.spec_from_file_location('results_table', _PATH)
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def make(tmp_path, rule='r', hashed=True):
    (tmp_path / 'PASS_RULE.md').write_text(rule)
    if hashed:
        (tmp_path / 'PASS_RULE.sha256').write_text(hashlib.sha256(b'r').hexdigest() + '  x\n')
    recs = [dict(seed=1, distance=0.0, in_bin=True, env_success=False, picked=True),
            dict(seed=2, distance=0.0, in_bin=False, env_success=True, picked=True),
            dict(seed=3, distance=0.5, in_bin=False, env_success=False, picked=False)]
    (tmp_path / 'results.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\nDONE\n')
    return str(tmp_path)


def test_counts_come_from_the_records_per_distance(tmp_path):
    out = rt.rows(make(tmp_path))
    assert out[0][1:6] == (0.0, 2, 1, 1, 2) and out[1][1:6] == (0.5, 1, 0, 0, 0)
    assert out[0][6] == 'rule hash ok'


def test_changed_or_unhashed_rule_is_flagged(tmp_path):
    assert rt.rows(make(tmp_path, rule='edited'))[0][6] == 'RULE CHANGED'
    sub = tmp_path / 'b'
    sub.mkdir()
    assert rt.rows(make(sub, hashed=False))[0][6] == 'no hash file'


def test_missing_results_exit_2(tmp_path):
    assert rt.rows(str(tmp_path)) == []
    assert rt.main([str(tmp_path)]) == 2
    assert rt.main([]) == 2
