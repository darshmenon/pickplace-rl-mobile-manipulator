"""Offline checks for navigate-then-pick helpers (no ROS spin)."""

import ast
from pathlib import Path

from pickplace_rl_mobile.nav_wbc_pick_node import parse_wbc_status
from pickplace_rl_mobile.pick_tree import PickTree, arrival_check


def test_parse_wbc_status():
    assert parse_wbc_status('{"done": true, "place_ok": true}')['place_ok'] is True
    assert parse_wbc_status('not-json') == {}
    assert parse_wbc_status(None) == {}


def test_pick_tree_hand_over_order():
    log = []

    def stage(name, ok=True):
        def fn():
            log.append(name)
            return ok, '' if ok else f'{name} failed'
        return fn

    tree = PickTree(
        navigate=stage('navigate'),
        verify_arrival=stage('verify_arrival'),
        pick=stage('pick'),
        verify_place=stage('verify_place'),
        **{'return': stage('return')},
    )
    assert tree.run().ok
    assert log == ['navigate', 'verify_arrival', 'pick', 'verify_place', 'return']


def test_arrival_matches_nav2_hand_over_budget():
    # 5 cm / ~0.1 rad — same numbers as nav2_params + nav_wbc_pick defaults
    ok = arrival_check(lambda: (0.04, 0.0, 0.05), (0.0, 0.0), 0.0, 0.05, 0.10)
    assert ok()[0]
    bad = arrival_check(lambda: (0.08, 0.0, 0.0), (0.0, 0.0), 0.0, 0.05, 0.10)
    assert not bad()[0]


def test_wait_for_start_does_not_auto_drive():
    """Nav2 owns the approach; wait_for_start must not pre-drive to odom 0."""
    src = Path(__file__).resolve().parents[1] / 'launch' / 'wbc_pickplace.launch.py'
    tree = ast.parse(src.read_text(encoding='utf-8'))
    text = src.read_text(encoding='utf-8')
    assert 'auto_drive = drive and' in text
    assert 'elif wait_start:' in text
    assert 'auto_drive' in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def test_default_pick_x_is_world_origin_in_map():
    """Online slam keeps map≈world; WBC park is map 0.0, return is spawn -0.8."""
    launch = Path(__file__).resolve().parents[1] / 'launch' / 'nav_wbc_pick.launch.py'
    text = launch.read_text(encoding='utf-8')
    assert "DeclareLaunchArgument('pick_x', default_value='0.0')" in text
    assert "DeclareLaunchArgument('return_x', default_value='-0.8')" in text
