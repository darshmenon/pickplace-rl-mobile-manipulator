"""Follow the cube inside Gazebo's unnamed pose list.

The ROS bridge drops the entity names from `dynamic_pose/info`, so the cube has to be recognised by
where it is. Matching on position alone once locked onto a robot link, so the rules are strict:

- the first lock needs an entry within `start_tol` of the known start pose, and it is only taken
  while the arm has not moved yet (links cannot be near the cube then),
- afterwards the same slot is followed as long as it moves continuously,
- if the list changes under it, only an entry next to the last cube pose is accepted.
"""

import numpy as np


class CubeFollower:

    def __init__(self, start_pos, start_tol=0.03, regain_tol=0.02, max_jump=0.15):
        self.last = np.asarray(start_pos, dtype=float).copy()
        self.start_tol = start_tol
        self.regain_tol = regain_tol
        self.max_jump = max_jump
        self.locked = False
        self._slot = self._n = None

    def _nearest(self, positions, tol):
        d = np.linalg.norm(positions - self.last, axis=1)
        k = int(np.argmin(d))
        return k if d[k] < tol else None

    def update(self, positions, arm_moved):
        """Return the cube position, or None when it cannot be identified in this message."""
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        n = len(positions)
        if n == 0 or (not self.locked and arm_moved):
            return None
        if self._slot is not None and n == self._n:
            if np.linalg.norm(positions[self._slot] - self.last) <= self.max_jump:
                self.last = positions[self._slot].copy()
                return self.last
        slot = self._nearest(positions, self.regain_tol if self.locked else self.start_tol)
        if slot is None:
            self._slot = None
            return None
        self._slot, self._n, self.locked = slot, n, True
        self.last = positions[slot].copy()
        return self.last
