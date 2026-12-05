import hashlib
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'runrule.py')
spec = importlib.util.spec_from_file_location('runrule', _PATH)
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def run_dir(tmp_path, rule='r', edited=False):
    (tmp_path / 'RULE.md').write_text('edited' if edited else rule)
    digest = hashlib.sha256(rule.encode()).hexdigest()
    (tmp_path / 'RULE.sha256').write_text(digest + '  RULE.md\n')
    (tmp_path / 'run.sh').write_text('#!/bin/bash\n')
    return str(tmp_path)


def test_seed_ranges_parse_and_backwards_is_refused():
    assert rr.parse_seeds('700-719') == (700, 719) and rr.parse_seeds('5') == (5, 5)
    with pytest.raises(ValueError):
        rr.parse_seeds('9-3')


def test_overlap_catches_a_shared_seed_and_edge_touching_ranges():
    used = [('a', 100, 119), ('b', 200, 219)]
    assert rr.overlaps((119, 130), used) == [('a', 100, 119)]
    assert rr.overlaps((120, 130), used) == []


def test_clean_run_passes_and_each_mistake_is_refused(tmp_path):
    ok = run_dir(tmp_path)
    assert rr.problems(ok, (700, 719), []) == []
    assert any('changed' in x for x in rr.problems(run_dir(tmp_path, edited=True), (1, 2), []))
    assert any('overlap' in x for x in rr.problems(ok, (100, 105), [('a', 100, 119)]))
    (tmp_path / 'run.sh').unlink()
    assert any('run.sh' in x for x in rr.problems(ok, (1, 2), []))
    assert rr.problems(str(tmp_path / 'nothing'), (1, 2), [])


def test_gate_command_waits_for_the_other_job_only_when_asked():
    plain = rr.gate_command('j', 40, '/x')
    assert plain[:3] == ['setsid', 'nohup', 'bash'] and 'until' not in plain[-1]
    after = rr.gate_command('j', 40, '/x', after='k')
    assert 'k done' in after[-1] and after[-1].index('until') < after[-1].index('gate_run')


def test_last_line_finds_the_job_and_missing_is_none(tmp_path):
    log = tmp_path / 'q.log'
    log.write_text('t a start\nt b waiting x=1\nt a done rc=0 \n')
    assert rr.last_line('a', str(log)).endswith('done rc=0')
    assert rr.last_line('zzz', str(log)) is None
    assert rr.last_line('a', str(tmp_path / 'none')) is None
