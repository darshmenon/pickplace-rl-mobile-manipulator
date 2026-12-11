"""Grasp and place verification from the real object pose, shared by the env, the WBC node and any
BT node.

A "place complete" log line is not evidence: once the log said so while the cube had never moved.
These
checks only trust the measured cube pose, never the controller's own phase counter.
"""

import numpy as np

LIFT_RISE = 0.04       # cube must rise this far above where it was grasped
HELD_XY = 0.03         # pads centred on the cube within this horizontal distance
HELD_Z = 0.025         # and level with it within this vertical distance
PLACE_XY = 0.10        # a placed cube lies within this of the target
OPEN_FINGER = 0.05     # finger_joint reading below this = gripper open
RETRACT_RISE = 0.10    # pinch rises this far after opening, well clear of the cube top
REST_Z_TOL = 0.004     # a released cube lies flat: centre within this of its resting height
STILL_TOL = 0.002      # and moves less than this over the last STILL_TICKS control ticks
STILL_TICKS = 5
DROP_DIST = 0.10       # a carried cube farther than this from the pinch point has been dropped
DROP_TICKS = 3         # for this many control ticks in a row
FALL_DROP = 0.05       # a cube this far below its start height has left the platform


def upright_tilt_deg(xmat):
    """Tilt of the body's own vertical axis from world up, in degrees.

    A glass uses this, not `tilt_deg`: a cylinder on its side still has a horizontal axis
    pointing up, which the cube check would treat as flat. 0 is upright, 90 is on its side.
    """
    up = abs(float(np.asarray(xmat, dtype=float).reshape(3, 3)[2, 2]))
    return float(np.degrees(np.arccos(min(1.0, up))))


def tilt_deg(xmat):
    """Angle in degrees between the cube's most upright axis and vertical (0 is resting flat).

    xmat is the flat 9 element body rotation matrix; its last row holds the vertical component of
    the three cube axes, so a cube lying on any face reads 0 and one on an edge reads 45. A cube
    leaning on a bin wall can sit 10 mm too high and still pass a height-only check.
    """
    up = float(np.max(np.abs(np.asarray(xmat, dtype=float).reshape(3, 3)[2])))
    return float(np.degrees(np.arccos(min(1.0, up))))


def is_held(finger, cube_pos, pinch_pos, finger_min, finger_max, xy_tol=HELD_XY, z_tol=HELD_Z):
    """Fingers closed on something (not air) and the cube sits between the pads."""
    rel = np.asarray(cube_pos, dtype=float) - np.asarray(pinch_pos, dtype=float)
    return bool(finger_min < finger < finger_max
                and np.linalg.norm(rel[:2]) < xy_tol and abs(rel[2]) < z_tol)


def cube_lifted(cube_z, grasp_z, rise=LIFT_RISE):
    """True once the cube itself (not just the gripper) is `rise` above its grasp height."""
    return bool(cube_z >= grasp_z + rise)


def cube_fallen(cube_z, start_z, drop=FALL_DROP):
    """True once the cube is clearly below where it started, so picking it again is pointless."""
    return bool(cube_z < start_z - drop)


def place_confirmed(cube_pos, target_pos, cube_start_pos, xy_tol=PLACE_XY, min_travel=0.10):
    """The cube is at the target AND really travelled there from where it started.

    The travel term rejects the incident where the cube was never lifted: it was already near the
    target (or never left its start), and the controller still reported a finished place.
    """
    cube, target, start = (np.asarray(v, dtype=float)
                           for v in (cube_pos, target_pos, cube_start_pos))
    at_target = np.linalg.norm(cube[:2] - target[:2]) < xy_tol
    travelled = np.linalg.norm(cube[:2] - start[:2]) >= min_travel
    return bool(at_target and travelled)


class DropDetector:
    """True once the carried cube has stayed away from the gripper for DROP_TICKS ticks.

    Looser than `is_held` on purpose: a carried cube can lag the pads by several centimetres.
    """

    def __init__(self):
        self.ticks = 0

    def step(self, cube_pos, pinch_pos):
        far = np.linalg.norm(np.asarray(cube_pos, dtype=float) - pinch_pos) > DROP_DIST
        self.ticks = self.ticks + 1 if far else 0
        return self.ticks >= DROP_TICKS


class ReleaseSequence:
    """Open the gripper, retract straight up, then wait for the cube to come to rest.

    Call `step` once per control tick. `stage` goes open -> retract -> settle -> done, and each of
    the first three gives up after `max_ticks` so a stuck arm ends in a failure, not a hang.
    `ok` is True only if the gripper opened, got clear, and the cube is flat and still.
    """

    def __init__(self, rest_z, max_ticks=50):
        self.target = None  # set from the pinch pose once the gripper is open
        self.rest_z = float(rest_z)
        self.max_ticks = max_ticks
        self.stage = 'open'
        self.ok = False
        self.reason = ''
        self._ticks = 0
        self._recent = []

    def _next(self, stage):
        self.stage, self._ticks = stage, 0

    def _fail(self, reason):
        self.reason = reason
        self._next('done')

    def step(self, finger, cube_pos, pinch_pos):
        """`cube_pos` is None when the cube pose is not current; that can never confirm a place."""
        if self.stage == 'done':
            return self.stage
        self._ticks += 1
        late = self._ticks >= self.max_ticks
        if self.stage == 'open':
            if finger < OPEN_FINGER:
                # the arm may still creep while the fingers open, so go up from where it is now
                self.target = np.array(pinch_pos, dtype=float) + [0.0, 0.0, RETRACT_RISE]
                self._next('retract')
            elif late:
                self._fail('gripper did not open')
        elif self.stage == 'retract':
            if pinch_pos[2] >= self.target[2] - 0.02:
                self._next('settle')
            elif late:
                self._fail('gripper did not retract')
        elif cube_pos is None:
            self._recent = []
            if late:
                self._fail('cube pose lost')
        else:
            self._recent = (self._recent + [np.array(cube_pos, dtype=float)])[-STILL_TICKS:]
            flat = abs(cube_pos[2] - self.rest_z) <= REST_Z_TOL
            still = (len(self._recent) == STILL_TICKS and
                     max(np.linalg.norm(p - self._recent[-1]) for p in self._recent) < STILL_TOL)
            if flat and still:
                self.ok = True
                self._next('done')
            elif late:
                self._fail('cube not at rest height' if not flat else 'cube still moving')
        return self.stage


class GraspTracker:
    """Per-episode record of the cube pose so the checks above need no controller state."""

    def __init__(self):
        self.start_pos = None
        self.grasp_z = None

    def reset(self, cube_pos):
        self.start_pos = np.asarray(cube_pos, dtype=float).copy()
        self.grasp_z = None

    def mark_grasp(self, cube_pos):
        self.grasp_z = float(cube_pos[2])

    def lifted(self, cube_pos):
        return self.grasp_z is not None and cube_lifted(cube_pos[2], self.grasp_z)

    def placed(self, cube_pos, target_pos):
        return self.start_pos is not None and place_confirmed(cube_pos, target_pos, self.start_pos)
