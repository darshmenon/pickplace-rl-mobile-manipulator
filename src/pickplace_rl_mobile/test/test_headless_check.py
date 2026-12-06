import importlib.util
import os

import numpy as np

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'headless_check.py')
spec = importlib.util.spec_from_file_location('headless_check', _PATH)
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)


def test_all_finite_catches_nan_and_inf_anywhere():
    assert hc.all_finite([1.0, 2.0], 3.0)
    assert not hc.all_finite([1.0, np.nan]) and not hc.all_finite(0.0, [np.inf])


def test_same_rollout_needs_every_value_equal():
    a = [(np.array([1.0, 2.0]), 0.5), (np.array([3.0, 4.0]), 1.0)]
    assert hc.same_rollout(a, [(o.copy(), r) for o, r in a])
    b = [(a[0][0], 0.5), (np.array([3.0, 4.0000001]), 1.0)]
    assert not hc.same_rollout(a, b) and not hc.same_rollout(a, a[:1])


def test_changed_arrays_names_only_what_moved_and_snapshot_reads_the_model():
    before = {'x': np.zeros(2), 'y': np.ones(2)}
    assert hc.changed_arrays(before, {'x': np.zeros(2), 'y': np.array([1.0, 2.0])}) == ['y']
    assert hc.changed_arrays(before, before) == []
