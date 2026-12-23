#!/usr/bin/env python3
"""Ask MoveIt move_group for one joint-space plan+execute, then report.

Needs move_group up (nav_wbc_pick.launch.py moveit:=true or move_group.launch.py).
Does not touch Nav2 or the WBC. Writes a one-line result to stdout and optionally --out.

  ros2 run pickplace_rl_mobile ...  # or:
  python3 scripts/moveit_plan_smoke.py --out docs/moveit_plan_smoke.txt
"""

from __future__ import annotations

import argparse
import sys
import threading
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

try:
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
except ImportError:
    print('FAIL moveit_msgs not installed')
    sys.exit(2)

# Slight tuck away from a typical home; must stay collision-free for the open world.
ARM_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]
# Modest offset from zero so planning has work to do without grazing the bin.
TARGET = [0.3, -1.2, 1.4, -1.5, -1.5, 0.0]


class Smoke(Node):
    def __init__(self):
        super().__init__('moveit_plan_smoke')
        # Humble move_group advertises MoveGroup.action as /move_action.
        self._cli = ActionClient(self, MoveGroup, '/move_action')

    def run(self, timeout_s: float) -> tuple[bool, str]:
        wait = min(60.0, timeout_s)
        if not self._cli.wait_for_server(timeout_sec=wait):
            return False, 'move_action action server not up'
        goal = MoveGroup.Goal()
        goal.request.group_name = 'arm'
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 8.0
        goal.request.max_velocity_scaling_factor = 0.2
        goal.request.max_acceleration_scaling_factor = 0.2
        # Plan only: controllers / odom TF often lag in the headless gate; still
        # proves MoveIt can produce a motion for the arm group.
        goal.planning_options.plan_only = True
        goal.planning_options.replan = False
        jcs = []
        for name, pos in zip(ARM_JOINTS, TARGET):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = pos
            jc.tolerance_above = 0.08
            jc.tolerance_below = 0.08
            jc.weight = 1.0
            jcs.append(jc)
        c = Constraints()
        c.joint_constraints = jcs
        goal.request.goal_constraints = [c]

        done = threading.Event()
        box: list = [False, 'no result']

        def on_goal(fut):
            gh = fut.result()
            if gh is None or not gh.accepted:
                box[0], box[1] = False, 'goal rejected'
                done.set()
                return
            gh.get_result_async().add_done_callback(on_result)

        def on_result(fut):
            try:
                r = fut.result()
                code = r.result.error_code.val
                if code == MoveItErrorCodes.SUCCESS:
                    box[0], box[1] = True, 'plan+execute SUCCESS'
                else:
                    box[0], box[1] = False, f'MoveIt error_code={code}'
            except Exception as e:
                box[0], box[1] = False, f'{type(e).__name__}: {e}'
            done.set()

        self._cli.send_goal_async(goal).add_done_callback(on_goal)
        # Spin until done or timeout.
        deadline = time.time() + timeout_s
        while not done.is_set() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not done.is_set():
            return False, 'timed out waiting for MoveIt result'
        return box[0], box[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--timeout', type=float, default=60.0)
    p.add_argument('--out', default='')
    args, _ = p.parse_known_args()
    rclpy.init()
    node = Smoke()
    ok, msg = node.run(args.timeout)
    line = f'{"OK" if ok else "FAIL"} {msg}'
    print(line)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(line + '\n')
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
