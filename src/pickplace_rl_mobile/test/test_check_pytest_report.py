import importlib.util
import os

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts',
                     'check_pytest_report.py')
spec = importlib.util.spec_from_file_location('check_pytest_report', _PATH)
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def write(tmp_path, tests, failures=0, errors=0, skipped=0):
    f = tmp_path / 'junit.xml'
    f.write_text(f'<testsuites><testsuite tests="{tests}" failures="{failures}" '
                 f'errors="{errors}" skipped="{skipped}"/></testsuites>')
    return str(f)


def test_big_clean_run_passes(tmp_path):
    assert cp.main([write(tmp_path, 110), '--min-tests', '100']) == 0


def test_a_suite_dropped_by_a_module_skip_fails(tmp_path):
    # 30 tests gone and 1 skip: pytest itself would exit 0 here
    assert cp.main([write(tmp_path, 80, skipped=1), '--min-tests', '100',
                    '--max-skipped', '5']) == 1


def test_too_many_skips_and_failures_and_empty_run_fail(tmp_path):
    assert cp.main([write(tmp_path, 110, skipped=20), '--max-skipped', '12']) == 1
    assert cp.main([write(tmp_path, 110, failures=1)]) == 1
    assert cp.main([write(tmp_path, 0)]) == 1


def test_unreadable_report_exits_2(tmp_path):
    assert cp.main([str(tmp_path / 'missing.xml')]) == 2
    bad = tmp_path / 'bad.xml'
    bad.write_text('not xml')
    assert cp.main([str(bad)]) == 2
