import importlib.util
import os

import numpy as np

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'demo_check.py')
spec = importlib.util.spec_from_file_location('demo_check', _PATH)
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def good(n=100):
    rng = np.random.default_rng(0)
    return dict(t=np.arange(n) * 0.05, state=rng.normal(size=(n, 6)),
                action=rng.normal(size=(n, 7)), frame_t=np.arange(n) * 0.05, success=1)


def test_clean_episode_has_no_flags():
    assert dc.check(good()) == ([], [])


def test_nan_is_flagged():
    ep = good()
    ep['state'][3, 2] = np.nan
    assert dc.check(ep)[0] == ['NAN']


def test_short_episode():
    assert 'SHORT' in dc.check(good(10))[0]


def test_backward_and_gapped_time():
    ep = good()
    ep['t'][50] = ep['t'][49]
    assert 'TIME_ORDER control' in dc.check(ep)[0]
    ep = good()
    ep['frame_t'][60:] += 1.0
    assert 'TIME_GAP camera' in dc.check(ep)[0]


def test_idle_whole_and_at_the_edges():
    ep = good()
    ep['action'][:60] = 0.0
    assert 'IDLE' in dc.check(ep)[0]
    ep = good()
    ep['action'][-45:] = 0.0
    assert 'IDLE' in dc.check(ep)[0]


def test_missing_frames_and_failed_episode():
    ep = good()
    ep['frame_t'] = ep['frame_t'][:20]
    ep['success'] = 0
    flags = dc.check(ep)[0]
    assert 'NO_FRAMES' in flags and 'FAILED' in flags


def test_absent_fields_are_skipped_not_passed():
    ep = good()
    del ep['frame_t'], ep['success']
    assert dc.check(ep) == ([], ['camera frames', 'success'])


def test_run_reports_files_and_unreadable(tmp_path):
    np.savez(tmp_path / 'a.npz', **good())
    (tmp_path / 'b.npz').write_text('junk')
    report, bad = dc.run([str(tmp_path)])
    assert [r['file'] for r in report] == ['a.npz'] and len(bad) == 1
    assert dc.main([str(tmp_path / 'empty')]) == 2


def _base(n=100):
    return dict(t=np.arange(n) * 0.05, state=np.zeros((n, 6)), action=np.ones((n, 7)))


def test_empty_episode_is_flagged_not_a_crash():
    ep = dict(t=np.array([]), state=np.zeros((0, 6)), action=np.zeros((0, 7)))
    assert 'SHORT' in dc.check(ep)[0]


def test_unequal_lengths_are_flagged():
    ep = _base()
    ep['state'] = np.zeros((90, 6))
    assert dc.check(ep)[0] == ['MALFORMED lengths of t, state and action differ']


def test_non_numeric_time_is_flagged_not_a_crash():
    ep = _base(2)
    ep['t'] = np.array(['a', 'b'])
    assert dc.check(ep)[0] == ['MALFORMED not numeric']


def test_nan_or_array_success_is_flagged_not_passed():
    for bad in (np.nan, np.array([1, 0])):
        ep = _base()
        ep['success'] = bad
        assert dc.check(ep)[0] == ['MALFORMED success']
    ep = _base()
    ep['success'] = np.array([1])
    assert dc.check(ep)[0] == []
