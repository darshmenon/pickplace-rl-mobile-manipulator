"""The WBC node's Gazebo cube feed from grasp to release. No sim, no ROS graph.

Regression cover for a node that stopped reading the cube pose from the lift
on, so a cube that had been lifted looked left behind and the gripper opened.
The node's own methods run on a stand-in object, so no publisher, timer or
MuJoCo model is needed.
"""

from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest

from pickplace_rl_mobile.cube_slot import CubeFollower
from pickplace_rl_mobile.grasp_check import DropDetector, GraspTracker, ReleaseSequence

# a skip mark, not importorskip: under the ROS pytest plugins a module-level skip drops every test
try:
    import control_msgs.action  # noqa: F401  (not part of the ros-base image)
    from pickplace_rl_mobile.wbc_node import WbcNode, _LIFT_Z
    _MISSING = ''
except ImportError as e:
    _MISSING = str(e)

pytestmark = pytest.mark.skipif(bool(_MISSING), reason=f'ROS packages missing: {_MISSING}')

START = np.array([0.45, 0.0, 0.1325])
LINK = np.array([0.1, 0.2, 0.3])
FINGER_ON_CUBE = 0.25


def make_node():
    node = NS(
        phase=1, release=None, done=False, closed_ticks=0, hold_ticks=3,
        use_perception=False, gt_object=True, perception_received=False,
        object_pos=START.copy(), _start_object_pos=START.copy(),
        _grasp_z=START[2],
        cube=CubeFollower(START), tracker=GraspTracker(), drop=DropDetector(),
        finger=0.0, grasp_finger=0.12, grasp_finger_max=0.70,
        target=np.array([0.5, 0.3, 0.14]), q=np.zeros(6), _last_cmd=None,
        env=NS(data=NS(site_xpos=[START.copy()])),
        ctrl=NS(pinch_id=0, stage=0, hold=0, reset=lambda: None),
        get_logger=lambda: NS(info=_ignore, warn=_ignore, error=_ignore),
    )
    node.tracker.reset(START)
    for name in ('_on_world_poses', '_update_phase', '_restart_pick'):
        setattr(node, name, MethodType(getattr(WbcNode, name), node))
    return node


def _ignore(*args, **kwargs):
    pass


def feed(node, *poses):
    node._on_world_poses(NS(transforms=[
        NS(transform=NS(translation=NS(
            x=float(p[0]), y=float(p[1]), z=float(p[2])))) for p in poses]))


def tick(node, pinch, cube):
    """One control tick: a pose message arrives, then the phases update."""
    node.env.data.site_xpos[0] = np.asarray(pinch, dtype=float)
    feed(node, LINK, cube)
    node._update_phase()


def grasp(node):
    feed(node, LINK, START)  # lock on before the arm moves
    node._last_cmd = np.zeros(6)
    node.finger, node.ctrl.hold = FINGER_ON_CUBE, 5
    for _ in range(node.hold_ticks):
        tick(node, START, START)
    assert node.phase == 3


def path(a, b, steps):
    return [a + (b - a) * s for s in np.linspace(0.0, 1.0, steps + 1)[1:]]


@pytest.mark.parametrize('phase', [1, 2, 3, 4, 5])
def test_cube_pose_is_followed_in_every_phase(phase):
    node = make_node()
    feed(node, LINK, START)
    node.phase, node._last_cmd = phase, np.zeros(6)
    moved = START + [0.0, 0.01, 0.1]
    feed(node, LINK, moved)
    assert np.allclose(node.object_pos, moved)


def test_cube_pose_is_followed_during_release():
    node = make_node()
    feed(node, LINK, START)
    node.phase, node._last_cmd = 5, np.zeros(6)
    node.release = ReleaseSequence(START[2])
    moved = START + [0.05, 0.1, 0.0]
    feed(node, LINK, moved)
    assert np.allclose(node.object_pos, moved)


def test_a_cube_that_rises_with_the_gripper_goes_to_transport():
    node = make_node()
    grasp(node)
    top = np.array([START[0], START[1], _LIFT_Z])
    for p in path(START, top, 10):
        tick(node, p, p)
    assert node.phase == 4


def test_a_cube_left_behind_by_the_gripper_restarts_the_pick():
    node = make_node()
    grasp(node)
    top = np.array([START[0], START[1], _LIFT_Z])
    seen = []
    for p in path(START, top, 10):
        tick(node, p, START)
        seen.append(node.phase)
    assert 4 not in seen
    assert node.phase in (1, 2)


def test_a_carried_cube_reaches_place_without_a_false_drop():
    node = make_node()
    grasp(node)
    top = np.array([START[0], START[1], _LIFT_Z])
    over = np.array([node.target[0], node.target[1], _LIFT_Z])
    seen = []
    for p in path(START, top, 10) + path(top, over, 20):
        tick(node, p, p + [-0.02, 0.0, -0.02])  # a held cube lags a little
        seen.append(node.phase)
    assert node.phase == 5
    assert seen == sorted(seen)


def test_a_cube_that_slips_out_during_transport_restarts_the_pick():
    node = make_node()
    grasp(node)
    top = np.array([START[0], START[1], _LIFT_Z])
    for p in path(START, top, 10):
        tick(node, p, p)
    assert node.phase == 4
    left = top - [0.0, 0.0, 0.2]
    for p in path(top, left, 4):  # a fall, seen often enough
        feed(node, LINK, p)
    for i in range(1, 6):
        tick(node, top + [0.0, 0.03 * i, 0.0], left)
    assert node.phase in (1, 2)


def test_a_lost_feed_cannot_confirm_a_place():
    node = make_node()
    node.gt_object = True
    node._cube_pose_now = MethodType(WbcNode._cube_pose_now, node)
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    release = ReleaseSequence(START[2])
    pinch = START + [0.0, 0.0, 0.02]
    release.step(0.0, node._cube_pose_now(), pinch)
    release.step(0.0, node._cube_pose_now(), release.target)
    for _ in range(60):
        feed(node, LINK)  # the cube is no longer in the list
        release.step(0.0, node._cube_pose_now(), release.target)
    assert not release.ok
    assert release.reason == 'cube pose lost'


def test_a_live_feed_still_confirms_a_place():
    node = make_node()
    node.gt_object = True
    node._cube_pose_now = MethodType(WbcNode._cube_pose_now, node)
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    release = ReleaseSequence(START[2])
    release.step(0.0, node._cube_pose_now(), START + [0.0, 0.0, 0.02])
    release.step(0.0, node._cube_pose_now(), release.target)
    for _ in range(20):
        feed(node, LINK, START)
        release.step(0.0, node._cube_pose_now(), release.target)
    assert release.ok


def test_a_short_gap_in_the_feed_is_not_a_lost_cube():
    node = make_node()
    node.gt_object = True
    node._cube_pose_now = MethodType(WbcNode._cube_pose_now, node)
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    feed(node, LINK)
    assert node._cube_pose_now() is not None
    feed(node, LINK, START)
    assert node.cube.missed == 0


def test_a_reorder_does_not_hand_the_lock_to_a_nearby_link():
    node = make_node()
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    finger_link = START + [0.0, 0.06, 0.04]
    feed(node, START, finger_link)  # same length, the two changed places
    assert np.allclose(node.object_pos, START)


def test_a_reorder_with_no_cube_entry_left_does_not_lock_a_link():
    node = make_node()
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    feed(node, START + [0.0, 0.06, 0.04], LINK)  # the cube is gone
    assert np.allclose(node.object_pos, START)  # nothing new was accepted
    assert node.cube.missed == 1


def test_a_fast_cube_with_no_neighbour_is_still_followed():
    node = make_node()
    feed(node, LINK, START)
    node._last_cmd = np.zeros(6)
    moved = START + [0.0, 0.1, 0.0]
    feed(node, LINK, moved)
    assert np.allclose(node.object_pos, moved)
