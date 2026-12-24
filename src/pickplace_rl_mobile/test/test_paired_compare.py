import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'scripts',
                  'paired_compare.py')
_spec = importlib.util.spec_from_file_location('paired_compare', _p)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def test_mcnemar_known_values():
    assert abs(pc.mcnemar_exact(22, 5) - 0.0015) < 5e-4
    assert pc.mcnemar_exact(0, 0) == 1.0
    assert pc.mcnemar_exact(5, 5) == 1.0


def test_compare_counts_discordant_pairs():
    a = {1: 1, 2: 1, 3: 0, 4: 0}
    b = {1: 1, 2: 0, 3: 1, 4: 0, 5: 1}
    r = pc.compare(a, b)
    assert (r['n'], r['a'], r['b'], r['only_a'], r['only_b']) == (4, 2, 2, 1, 1)


def test_wilson_contains_rate():
    lo, hi = pc.wilson(188, 200)
    assert lo < 0.94 < hi
