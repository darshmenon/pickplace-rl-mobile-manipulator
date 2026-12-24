import importlib.util
import os

import pytest
import yaml

pytest.importorskip('launch_ros')
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'multi_robot_nav', os.path.join(_here, '..', 'launch', 'multi_robot_nav.launch.py'))
mrn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mrn)
PARAMS = os.path.join(_here, '..', 'config', 'nav2_params.yaml')


def _text(name):
    with open(mrn._per_robot_params(PARAMS, name)) as f:
        return f.read()


def test_frames_and_topics_are_per_robot():
    t = _text('robot1')
    assert 'robot1/base_link' in t and 'robot1/odom' in t
    assert '/robot1/odom' in t and '/robot1/scan' in t


def test_robots_do_not_share_names_and_map_stays_shared():
    t = _text('robot2')
    assert 'robot1' not in t
    assert 'robot2/map' not in t


def test_output_is_valid_yaml():
    assert isinstance(yaml.safe_load(_text('robot1')), dict)


def test_smoother_frame_is_per_robot():
    params = yaml.safe_load(_text('robot1'))['smoother_server']['ros__parameters']
    assert params['robot_base_frame'] == 'robot1/base_link'
