"""Pad and inner-finger friction must survive the URDF to SDF conversion Gazebo uses.

Gazebo reads the SDF that `gz sdf -p` makes from the URDF. A <gazebo reference> block can
leave the SDF friction block empty, so the pads silently run at the default friction. This
test converts both URDFs and checks mu and mu2 on the collisions of the inner fingers and
pads. It needs no simulation and skips when `gz` or the mesh packages are missing.
"""
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from pickplace_rl_mobile.pad_joints import fix_pad_joints

import pytest

URDF_DIR = os.path.join(os.path.dirname(__file__), '..', 'urdf')
# gz sdf lumps the fixed pad links into their parent finger link, so each finger link
# carries two collisions: the finger mesh and the pad box (named *_pad_collision*).
LINKS = ('left_inner_finger', 'right_inner_finger')
EXPECTED_MU = 2.0


def _package_dirs():
    pytest.importorskip('ament_index_python')
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    out = {}
    for name in ('ur_description', 'robotiq_2f_85_gripper_visualization'):
        try:
            out[name] = get_package_share_directory(name)
        except PackageNotFoundError:
            pytest.skip(f'package {name} not installed')
    return out


def _convert(urdf_name, fixed_pads=False):
    if shutil.which('gz') is None:
        pytest.skip('gz not installed')
    pkgs = _package_dirs()
    text = open(os.path.join(URDF_DIR, urdf_name)).read()
    if fixed_pads:
        text = fix_pad_joints(text)
    text = re.sub(r'package://([A-Za-z0-9_]+)/',
                  lambda m: 'file://' + pkgs.get(m.group(1), m.group(1)) + '/', text)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, urdf_name)
        open(path, 'w').write(text)
        res = subprocess.run(['gz', 'sdf', '-p', path], capture_output=True, text=True,
                             timeout=120)
    if res.returncode != 0 or '<sdf' not in res.stdout:
        pytest.skip('gz sdf could not convert the URDF: ' + res.stderr[-200:])
    return ET.fromstring(res.stdout[res.stdout.index('<sdf'):])


@pytest.mark.parametrize('fixed_pads', [False, True])
@pytest.mark.parametrize('urdf', ['mobile_ur3_vel.urdf', 'mobile_ur3.urdf'])
def test_finger_and_pad_friction_in_converted_sdf(urdf, fixed_pads):
    root = _convert(urdf, fixed_pads)
    found = {}
    for link in root.iter('link'):
        if link.get('name') in LINKS:
            for col in link.iter('collision'):
                ode = col.find('surface/friction/ode')
                mu = None if ode is None else ode.findtext('mu')
                mu2 = None if ode is None else ode.findtext('mu2')
                found.setdefault(link.get('name'), []).append((mu, mu2))
    assert set(found) == set(LINKS), f'missing links in SDF: {set(LINKS) - set(found)}'
    for link, values in found.items():
        assert len(values) >= 2, f'{link} should carry the finger and the pad collision'
        for mu, mu2 in values:
            assert mu is not None and float(mu) == EXPECTED_MU, f'{link} mu={mu} in {urdf}'
            assert mu2 is not None and float(mu2) == EXPECTED_MU, f'{link} mu2={mu2} in {urdf}'
