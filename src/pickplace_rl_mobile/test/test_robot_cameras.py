import os
import xml.etree.ElementTree as ET

import pytest

from pickplace_rl_mobile.robot_cameras import (
    add_cameras, bridge_arguments, bridge_remappings, camera_info_topics,
    camera_topics, depth_topics, points_topics,
)

URDF = os.path.join(os.path.dirname(__file__), '..', 'urdf', 'mobile_ur3.urdf')


def _urdf():
    with open(URDF) as f:
        return f.read()


@pytest.mark.parametrize('mode,n', [('base', 1), ('wrist', 1), ('both', 2)])
def test_rgbd_cameras_added_and_wellformed(mode, n):
    xml = add_cameras(_urdf(), mode)
    root = ET.fromstring(xml)
    links = {link.get('name') for link in root.findall('link')}
    sensors = [s for s in root.iter('sensor') if s.get('type') == 'rgbd_camera']
    assert len(sensors) == n
    assert len(camera_topics(mode)) == n
    assert len(depth_topics(mode)) == n
    assert len(camera_info_topics(mode)) == n
    for sensor in sensors:
        assert sensor.find('camera') is not None
        topic = sensor.find('topic')
        assert topic is not None and topic.text.strip().endswith('_cam')
        frame = sensor.find('gz_frame_id')
        assert frame is not None and frame.text.strip().endswith('_depth_frame')
        assert sensor.find('output') is not None
        assert (sensor.get('name') or '').endswith('_cam')
    for joint in root.findall('joint'):
        if joint.get('name', '').endswith('_cam_joint'):
            assert joint.find('parent').get('link') in links
            assert joint.find('child').get('link') in links
    if mode in ('wrist', 'both'):
        assert 'disableFixedJointLumping' in xml
        assert 'wrist_cam_depth_frame' in links


def test_bridge_args_and_realsense_remaps():
    args = bridge_arguments('both', points=False)
    assert any('depth_image' in a for a in args)
    assert any('/base_cam/image@' in a for a in args)
    remaps = dict(bridge_remappings('both', points=True))
    assert remaps['/base_cam/image'] == '/base_cam/color/image_raw'
    assert remaps['/base_cam/depth_image'] == '/base_cam/depth/image_rect_raw'
    assert remaps['/base_cam/points'] == '/base_cam/depth/color/points'
    assert remaps['/wrist_cam/points'] == '/wrist_cam/depth/color/points'
    assert points_topics('base') == ['base_cam/depth/color/points']


def test_default_urdf_has_no_camera():
    assert 'type="camera"' not in _urdf()
    assert 'rgbd_camera' not in _urdf()


def test_mobile_planning_scene_yaml_matches_ur3_topic_layout():
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', 'config',
                        'get_planning_scene_mobile.yaml')
    with open(path) as f:
        data = yaml.safe_load(f)
    params = data['get_planning_scene_server']['ros__parameters']
    assert params['point_cloud_topic'] == '/base_cam/depth/color/points'
    assert params['rgb_image_topic'] == '/base_cam/color/image_raw'
    assert params['target_frame'] == 'dummy_root'


def test_bad_mode_and_double_add():
    with pytest.raises(ValueError):
        add_cameras(_urdf(), 'side')
    with pytest.raises(ValueError):
        add_cameras(add_cameras(_urdf(), 'wrist'), 'wrist')
