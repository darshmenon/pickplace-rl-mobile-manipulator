import importlib.util
import os

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'scripts', 'failure_chart.py')
spec = importlib.util.spec_from_file_location('failure_chart', _PATH)
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)


def rec(seed, distance, in_bin):
    return dict(seed=seed, distance=distance, picked=True, released=True, in_bin=in_bin,
                env_success=in_bin, steps=100, cube_end=[0.6, 0.18, 0.1325])


def test_one_bar_per_run_and_distance_and_counts_match_the_sorter():
    runs = [('a', [rec(1, 0.0, True), rec(2, 0.0, False), rec(3, 0.5, True)])]
    out = fc.bars(runs)
    assert [n for n, _ in out] == ['a\nD=0', 'a\nD=0.5']
    assert out[0][1]['IN_BIN'] == 1 and sum(out[0][1].values()) == 2


def test_bad_arguments_and_unreadable_files_exit_2(tmp_path):
    assert fc.main(['x.png']) == 2
    assert fc.main([str(tmp_path / 'o.png'), 'a=' + str(tmp_path / 'missing')]) == 2
