import importlib.util
import os
import shutil
import xml.etree.ElementTree as ET

import pytest
import yaml

from pickplace_rl_mobile.robot_cameras import bridge_remappings
from pickplace_rl_mobile.robot_description_ns import (
    bridge_arguments, camera_remaps, controllers_yaml, frame_prefix, namespaced_urdf)

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _controllers_src(tmp_path):
    src = tmp_path / 'ros2_controllers.yaml'
    src.write_text(yaml.safe_dump({
        'controller_manager': {'ros__parameters': {'update_rate': 100}},
        'arm_controller': {'ros__parameters': {'joints': ['shoulder_pan_joint']}}}))
    return str(src)


def test_default_urdf_from_installed_layout(tmp_path, monkeypatch):
    packages = pytest.importorskip('ament_index_python.packages')
    module_dir = tmp_path / 'local/lib/python3.10/dist-packages/pickplace_rl_mobile'
    share = tmp_path / 'share/pickplace_rl_mobile'
    module_dir.mkdir(parents=True)
    (share / 'urdf').mkdir(parents=True)
    shutil.copy(os.path.join(_PKG, 'pickplace_rl_mobile', 'robot_description_ns.py'), module_dir)
    shutil.copy(os.path.join(_PKG, 'urdf', 'mobile_ur3.urdf'), share / 'urdf')
    monkeypatch.setattr(packages, 'get_package_share_directory', lambda name: str(share))
    spec = importlib.util.spec_from_file_location(
        'installed_ns', module_dir / 'robot_description_ns.py')
    installed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installed)
    assert '/robot1/cmd_vel' in installed.namespaced_urdf('robot1')


def test_one_controller_file_holds_every_robot(tmp_path):
    out = controllers_yaml(['robot1', 'robot2'], src=_controllers_src(tmp_path),
                           out_dir=str(tmp_path))
    with open(out) as f:
        text = f.read()
    assert '&id' not in text
    params = yaml.safe_load(text)
    for name in ('robot1', 'robot2'):
        assert params['/%s/controller_manager' % name]['ros__parameters']['update_rate'] == 100
        assert '/%s/arm_controller' % name in params


def test_controller_file_reaches_nodes_through_global_arguments(tmp_path):
    """What gz_ros2_control does: the file is a global argument, controllers read it by name."""
    rclpy = pytest.importorskip('rclpy')
    out = controllers_yaml(['robot1', 'robot2'], src=_controllers_src(tmp_path),
                           out_dir=str(tmp_path))
    context = rclpy.Context()
    rclpy.init(args=['--ros-args', '--params-file', out], context=context)
    try:
        for name in ('robot1', 'robot2'):
            node = rclpy.create_node(
                'arm_controller', namespace='/' + name, context=context, enable_rosout=False,
                start_parameter_services=False,
                automatically_declare_parameters_from_overrides=True)
            assert list(node.get_parameter('joints').value) == ['shoulder_pan_joint']
            node.destroy_node()
    finally:
        rclpy.shutdown(context=context)


def test_topics_and_frames_are_prefixed():
    root = ET.fromstring(namespaced_urdf('robot2'))
    assert root.get('name') == 'robot2'
    text = ET.tostring(root, encoding='unicode')
    for want in ('/robot2/cmd_vel', '/robot2/odom', 'robot2/odom', 'robot2/dummy_root',
                 '/robot2/joint_states', '/robot2/scan', 'robot2/lidar_link'):
        assert want in text
    assert '<topic>/cmd_vel</topic>' not in text


def test_link_names_unchanged():
    root = ET.fromstring(namespaced_urdf('robot2'))
    assert root.find("link[@name='chassis_link']") is not None


def test_two_robots_do_not_share_topics():
    a = namespaced_urdf('robot1')
    b = namespaced_urdf('robot2')
    assert '/robot2/' not in a and '/robot1/' not in b


def test_cameras_namespaced():
    text = namespaced_urdf('robot1', camera_mode='base')
    assert '/robot1/base_cam' in text and 'robot1/base_cam_depth_frame' in text
    assert any('/robot1/base_cam/image' in a for a in bridge_arguments('robot1', 'base'))
    assert len(camera_remaps('robot1', 'base')) == len(bridge_remappings('base'))
    assert camera_remaps('robot1') == []


def test_controller_plugin_namespace_and_file():
    text = namespaced_urdf('robot1', controllers_file='/x/robot1.yaml')
    assert '<namespace>/robot1</namespace>' in text and '/x/robot1.yaml' in text


def test_frame_prefix():
    assert frame_prefix('robot1') == 'robot1/'
