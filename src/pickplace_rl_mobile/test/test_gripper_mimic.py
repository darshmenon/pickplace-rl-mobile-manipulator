"""The env's gripper mimic table must agree with the URDF the Gazebo robot uses."""
import os
import xml.etree.ElementTree as ET

import pytest

URDF_DIR = os.path.join(os.path.dirname(__file__), '..', 'urdf')


def _urdf_mimics(name):
    root = ET.parse(os.path.join(URDF_DIR, name)).getroot()
    out = {}
    for joint in root.iter('joint'):
        mimic = joint.find('mimic')
        if mimic is not None and mimic.get('joint') == 'finger_joint':
            out[joint.get('name')] = float(mimic.get('multiplier'))
    return out


@pytest.mark.parametrize('urdf', ['mobile_ur3.urdf', 'mobile_ur3_vel.urdf'])
def test_mimic_multipliers_match_urdf(urdf):
    pytest.importorskip('gymnasium')
    from pickplace_rl_mobile.pickplace_env_base import _GRIPPER_MIMIC_MULTIPLIERS
    urdf_mimics = _urdf_mimics(urdf)
    for joint, multiplier in _GRIPPER_MIMIC_MULTIPLIERS.items():
        assert joint in urdf_mimics, f'{joint} has no mimic of finger_joint in {urdf}'
        assert urdf_mimics[joint] == multiplier, (
            f'{joint}: env table {multiplier}, {urdf} {urdf_mimics[joint]}')


def test_finger_joint_limit_matches_env_range():
    root = ET.parse(os.path.join(URDF_DIR, 'mobile_ur3.urdf')).getroot()
    limit = next(j for j in root.iter('joint') if j.get('name') == 'finger_joint').find('limit')
    assert float(limit.get('lower')) == 0.0
    assert float(limit.get('upper')) == 0.8
