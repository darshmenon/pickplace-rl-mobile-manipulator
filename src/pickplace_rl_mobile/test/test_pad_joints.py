"""The opt-in fixed pad joints change the two pad joints and nothing else. No sim."""
import math
import os
import xml.etree.ElementTree as ET

from pickplace_rl_mobile.pad_joints import GRASP_ANGLE, PAD_JOINTS, fix_pad_joints

import pytest

URDF_DIR = os.path.join(os.path.dirname(__file__), '..', 'urdf')


def load(name):
    return open(os.path.join(URDF_DIR, name)).read()


def joints(text):
    return {j.get('name'): j for j in ET.fromstring(text).findall('joint')}


@pytest.mark.parametrize('urdf', ['mobile_ur3.urdf', 'mobile_ur3_vel.urdf'])
def test_only_the_pad_joints_change(urdf):
    before, after = joints(load(urdf)), joints(fix_pad_joints(load(urdf)))
    assert set(before) == set(after)
    changed = {n for n in before
               if ET.tostring(before[n]).strip() != ET.tostring(after[n]).strip()}
    assert changed == set(PAD_JOINTS)
    for name in PAD_JOINTS:
        joint = after[name]
        assert joint.get('type') == 'fixed' and joint.find('mimic') is None
        assert joint.find('origin').get('xyz') == before[name].find('origin').get('xyz')
        assert float(joint.find('origin').get('rpy').split()[0]) == -GRASP_ANGLE


def test_grasp_angle_puts_parallel_pads_on_the_cube_faces():
    j = joints(load('mobile_ur3.urdf'))

    def yz(name):
        return [float(v) for v in j[name].find('origin').get('xyz').split()][1:]

    pivot = abs(yz('finger_joint')[0])
    knuckle = [a + b for a, b in zip(yz('left_outer_finger_joint'), yz('left_inner_finger_joint'))]
    pad = yz('left_inner_finger_pad_joint')
    # parallel pads: only the knuckle rotates, the pad offset stays upright
    swung = knuckle[0] * math.cos(GRASP_ANGLE) - knuckle[1] * math.sin(GRASP_ANGLE)
    centre = pivot + swung + pad[0]
    assert 2 * centre - 0.00635 == pytest.approx(0.065, abs=0.0002)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        fix_pad_joints(load('mobile_ur3.urdf'), 1.5)
    with pytest.raises(ValueError):
        fix_pad_joints('<robot/>')
