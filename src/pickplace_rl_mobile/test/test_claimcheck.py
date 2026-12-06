import importlib.util
import os

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'claimcheck.py')
spec = importlib.util.spec_from_file_location('claimcheck', _PATH)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

README = '''| Run | Change | D = 0 | D = 0.5 | D = 1.0 | D = 1.5 |
|---|---|---|---|---|---|
| level 1 | none | 9 | 12 | 4 | 0 |
| level 1b | low release | 14 | 13 | | |

A second comparison: the clone succeeded on 3 of 4 (0.75) and DAgger round 2 on 4 of 4 (1.0).
Paired by seed, 1 seeds fail only for the clone, 0 only for DAgger, 3 both succeed; McNemar exact
test p = 1.0, so nothing.
'''


def write_csv(path, oks):
    rows = ''.join(f'{8000 + i},{int(o)}\n' for i, o in enumerate(oks))
    path.write_text('seed,success\n' + rows)


def test_level_table_parses_blank_cells_and_all_distances():
    t = cc.parse_level_table(README)
    assert t['level 1'] == {0.0: 9, 0.5: 12, 1.0: 4, 1.5: 0}
    assert t['level 1b'] == {0.0: 14, 0.5: 13}


def test_mcnemar_matches_known_values():
    assert cc.mcnemar_exact(0, 0) == 1.0
    assert abs(cc.mcnemar_exact(11, 36) - 0.000346) < 1e-5
    assert cc.mcnemar_exact(3, 3) == 1.0


def test_dagger_check_passes_on_matching_data_and_flags_a_changed_number(tmp_path):
    write_csv(tmp_path / 'clone.csv', [1, 1, 1, 0])
    write_csv(tmp_path / 'dagger.csv', [1, 1, 1, 1])
    rows = cc.check_dagger(README, str(tmp_path))
    assert [r[1] for r in rows] == ['OK', 'OK', 'OK']
    wrong = README.replace('on 3 of 4', 'on 4 of 4')
    assert 'MISMATCH' in [r[1] for r in cc.check_dagger(wrong, str(tmp_path))]


def test_missing_data_is_not_checkable_not_ok(tmp_path):
    assert cc.check_dagger(README, str(tmp_path))[0][1] == 'NOT CHECKABLE'
    assert cc.check_levels(README, None)[0][1] == 'NOT CHECKABLE'
    assert cc.check_dagger('no paragraph', str(tmp_path))[0][1] == 'NOT CHECKABLE'
