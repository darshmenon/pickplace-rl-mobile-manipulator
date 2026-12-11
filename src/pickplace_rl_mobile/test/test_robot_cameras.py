import os
import xml.etree.ElementTree as ET

import pytest

from pickplace_rl_mobile.robot_cameras import add_cameras, camera_topics

URDF = os.path.join(os.path.dirname(__file__), '..', 'urdf', 'mobile_ur3.urdf')


def _urdf():
    with open(URDF) as f:
        return f.read()


@pytest.mark.parametrize('mode,n', [('base', 1), ('wrist', 1), ('both', 2)])
def test_cameras_added_and_wellformed(mode, n):
    root = ET.fromstring(add_cameras(_urdf(), mode))
    links = {link.get('name') for link in root.findall('link')}
    sensors = [s for s in root.iter('sensor') if s.get('type') == 'camera']
    assert len(sensors) == n == len(camera_topics(mode))
    for joint in root.findall('joint'):
        if joint.get('name', '').endswith('_cam_joint'):
            assert joint.find('parent').get('link') in links
            assert joint.find('child').get('link') in links


def test_default_urdf_has_no_camera():
    assert 'type="camera"' not in _urdf()


def test_bad_mode_and_double_add():
    with pytest.raises(ValueError):
        add_cameras(_urdf(), 'side')
    with pytest.raises(ValueError):
        add_cameras(add_cameras(_urdf(), 'wrist'), 'wrist')
