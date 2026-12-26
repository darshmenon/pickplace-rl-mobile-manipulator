import importlib.util
import os

import pytest

pytest.importorskip('launch_ros')
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'multi_robot_spawn', os.path.join(_here, '..', 'launch', 'multi_robot_spawn.launch.py'))
mrs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mrs)


def _context(robots, spacing='2.0'):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument
    ctx = LaunchContext()
    for k, v in (('robots', robots), ('spacing', spacing), ('x', '0.0')):
        DeclareLaunchArgument(k, default_value=v).execute(ctx)
    return ctx


def _needs_moveit_config():
    from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
    try:
        get_package_share_directory('moveit_config')
    except PackageNotFoundError:
        pytest.skip('moveit_config is not built')


def test_launch_description_builds():
    assert len(mrs.generate_launch_description().entities) >= 5


def test_four_actions_per_robot(monkeypatch):
    _needs_moveit_config()
    monkeypatch.delenv('ROBOT_CAMERAS', raising=False)
    assert len(mrs._robots(_context('a,b,c'))) == 12


def test_every_robot_gets_the_same_controller_file(monkeypatch):
    monkeypatch.delenv('ROBOT_CAMERAS', raising=False)
    calls, files = [], []
    real = mrs.namespaced_urdf
    monkeypatch.setattr(mrs, 'controllers_yaml',
                        lambda names: calls.append(list(names)) or '/x/all.yaml')

    def spy(name, **kwargs):
        files.append(kwargs['controllers_file'])
        return real(name, **kwargs)

    monkeypatch.setattr(mrs, 'namespaced_urdf', spy)
    mrs._robots(_context('a,b'))
    assert calls == [['a', 'b']]
    assert files == ['/x/all.yaml', '/x/all.yaml']


def test_cameras_option_builds(monkeypatch):
    _needs_moveit_config()
    monkeypatch.setenv('ROBOT_CAMERAS', 'both')
    assert len(mrs._robots(_context('a,b'))) == 8


def test_package_uris_resolve_or_stay():
    assert mrs._resolve_uris('package://no_such_pkg/x.stl') == 'package://no_such_pkg/x.stl'
