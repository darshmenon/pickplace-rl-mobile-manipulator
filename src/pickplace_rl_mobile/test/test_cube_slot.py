"""Cube identification in Gazebo's unnamed pose list, and the reach-test platform. No sim."""

import os
import xml.etree.ElementTree as ET

import numpy as np

from pickplace_rl_mobile.cube_slot import CubeFollower

START = [0.45, 0.0, 0.1325]
LINK = [0.1, 0.2, 0.3]


def test_locks_on_cube_and_follows_it_through_a_lift():
    f = CubeFollower(START)
    assert np.allclose(f.update([LINK, START], arm_moved=False), START)
    for z in np.linspace(0.14, 0.36, 10):
        pos = f.update([LINK, [0.45, 0.0, z]], arm_moved=True)
        assert np.isclose(pos[2], z)


def test_never_locks_onto_a_link_once_the_arm_moves():
    # the cube fell off the platform, later a gripper link passes its start pose
    f = CubeFollower(START)
    assert f.update([[0.33, 0.0, 0.032], LINK], arm_moved=False) is None
    assert f.update([[0.33, 0.0, 0.032], START], arm_moved=True) is None
    assert not f.locked


def test_first_lock_rejects_far_entries():
    f = CubeFollower(START)
    assert f.update([[0.52, 0.0, 0.1325]], arm_moved=False) is None


def test_changed_list_only_regains_next_to_the_last_pose():
    f = CubeFollower(START)
    f.update([LINK, START], arm_moved=False)
    assert f.update([[0.40, 0.0, 0.14], LINK, LINK], arm_moved=True) is None
    pos = f.update([LINK, LINK, [0.452, 0.0, 0.133]], arm_moved=True)
    assert np.allclose(pos, [0.452, 0.0, 0.133])


def test_reordered_list_does_not_jump_to_another_entry():
    f = CubeFollower(START)
    f.update([LINK, START], arm_moved=False)
    assert np.allclose(f.update([START, LINK], arm_moved=True), START)


def test_reach_world_platform_holds_the_cube_and_clears_the_chassis():
    path = os.path.join(os.path.dirname(__file__), '..', 'worlds', 'pickplace_world_reach.world')
    world = ET.parse(path).getroot().find('world')
    assert world.get('name') == 'pickplace_world'  # topic names depend on it
    platform = world.find("model[@name='object_bin']")
    centre = float(platform.find('pose').text.split()[0])
    size = float(platform.find('link/collision/geometry/box/size').text.split()[0])
    near, far = centre - size / 2, centre + size / 2
    assert near > 0.26  # front caster reaches x 0.24 with the base at the origin
    for cube_x in (0.40, 0.45, 0.50):
        assert near + 0.03 < cube_x - 0.0325 and cube_x + 0.0325 < far
