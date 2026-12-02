import importlib.util
import json
import os

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'failure_sort.py')
spec = importlib.util.spec_from_file_location('failure_sort', _PATH)
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def rec(**kw):
    base = dict(seed=1, distance=0.0, picked=True, released=True, env_success=False,
                steps=100, in_bin=False, cube_end=[0.6, 0.18, 0.1325])
    base.update(kw)
    return base


def test_each_group():
    assert fs.classify(rec(in_bin=True)) == 'IN_BIN'
    assert fs.classify(rec(picked=False, released=False, steps=625)) == 'NOT_PICKED_STALL'
    assert fs.classify(rec(picked=False, released=False, steps=26)) == 'NOT_PICKED_EARLY'
    assert fs.classify(rec(released=False)) == 'DROPPED_AFTER_PICK'
    assert fs.classify(rec(cube_end=[0.8, 0.18, 0.1325])) == 'RELEASED_OFF_TARGET'
    assert fs.classify(rec(cube_end=[0.6, 0.18, 0.15])) == 'RELEASED_NOT_FLAT'


def test_bin_moves_with_distance():
    far = rec(distance=1.0, cube_end=[1.6, 0.18, 0.15])
    assert fs.classify(far) == 'RELEASED_NOT_FLAT'
    assert fs.classify(rec(distance=1.0, cube_end=[0.6, 0.18, 0.15])) == 'RELEASED_OFF_TARGET'


def test_missing_cube_end_is_off_target_not_a_crash():
    assert fs.classify(rec(cube_end=None)) == 'RELEASED_OFF_TARGET'


def test_every_episode_lands_in_exactly_one_group_and_disagreement_counts():
    rs = [rec(seed=1, in_bin=True, env_success=False), rec(seed=2),
          rec(seed=3, picked=False, released=False, steps=600),
          rec(seed=4, distance=0.5, in_bin=True, env_success=True)]
    out = fs.sort_records(rs)
    assert sum(len(v) for v in out[0.0]['groups'].values()) == out[0.0]['n'] == 3
    assert out[0.0]['disagree'] == 1 and out[0.5]['disagree'] == 0


def test_bad_lines_are_skipped_and_empty_file_exits_2(tmp_path):
    f = tmp_path / 'r.jsonl'
    f.write_text(json.dumps(rec()) + '\nnot json\n[1]\n\n')
    got, bad = fs.load(str(f))
    assert len(got) == 1 and bad == 2
    empty = tmp_path / 'e.jsonl'
    empty.write_text('')
    assert fs.main([str(empty)]) == 2
    assert fs.main([str(f)]) == 0


def test_disagreement_direction_and_commanded_no_move_are_reported():
    rs = [rec(seed=1, env_success=True, in_bin=False),
          rec(seed=2, env_success=False, in_bin=True),
          rec(seed=3, cmd_no_move_steps=80), rec(seed=4, cmd_no_move_steps=10)]
    d = fs.sort_records(rs)[0.0]
    assert d['flag_only'] == [1] and d['judge_only'] == [2]
    assert d['cmd_no_move'] == [3]
