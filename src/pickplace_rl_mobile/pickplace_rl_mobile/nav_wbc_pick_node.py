#!/usr/bin/env python3
"""Navigate-then-pick: Nav2 (or odom drive) then PickTree hand-off to the WBC.

  Sequence: NavigateToPose -> VerifyArrival -> /wbc/start_pick -> wait place -> ReturnToStart

Needs slam_toolbox + Nav2 (`nav_map.launch.py`) and `wbc_node` with wait_for_start:=true.
Uses a MultiThreadedExecutor so the blocking /run service still receives odom, TF and
Nav2 action results.

  ros2 launch pickplace_rl_mobile nav_wbc_pick.launch.py
  ros2 service call /nav_wbc_pick/run std_srvs/srv/Trigger {}

approach_mode:=odom skips Nav2 and drives on /cmd_vel to odom_pick_x (same as drive_to).
"""

from __future__ import annotations

import json
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from pickplace_rl_mobile.drive_to import drive_speed
from pickplace_rl_mobile.pick_tree import PickTree, arrival_check

try:
    from nav2_msgs.action import NavigateToPose
    NAV2_AVAILABLE = True
except ImportError:
    NAV2_AVAILABLE = False

try:
    from tf2_ros import Buffer, TransformListener
    TF2_AVAILABLE = True
except ImportError:
    TF2_AVAILABLE = False


def parse_wbc_status(raw: str) -> dict:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


class NavWbcPickNode(Node):
    def __init__(self):
        super().__init__('nav_wbc_pick')
        self.cb = ReentrantCallbackGroup()
        # Default pick: map≈world, WBC fixed_base parks at world/map 0; spawn is -0.8.
        self.declare_parameter('pick_x', 0.0)
        self.declare_parameter('pick_y', 0.0)
        self.declare_parameter('pick_yaw', 0.0)
        self.declare_parameter('return_x', -0.8)
        self.declare_parameter('return_y', 0.0)
        self.declare_parameter('return_yaw', 0.0)
        self.declare_parameter('xy_tol', 0.05)
        self.declare_parameter('yaw_tol', 0.10)
        self.declare_parameter('nav_timeout_s', 300.0)
        self.declare_parameter('pick_timeout_s', 180.0)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('approach_mode', 'nav2')  # nav2 | odom
        self.declare_parameter('odom_pick_x', 0.0)
        self.declare_parameter('odom_return_x', -0.8)
        self.declare_parameter('odom_speed', 0.3)
        self.declare_parameter('odom_tol', 0.02)
        self.declare_parameter('map_wait_s', 60.0)

        self._wbc = {}
        self._busy = False
        self._lock = threading.Lock()
        self._odom_x = None
        self._tf = None
        if TF2_AVAILABLE:
            self._tf = Buffer()
            self._tf_listener = TransformListener(self._tf, self)

        self.create_subscription(String, '/wbc/status', self._on_wbc, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self._cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self._start_cli = self.create_client(
            Trigger, '/wbc/start_pick', callback_group=self.cb)
        self._nav = None
        if NAV2_AVAILABLE:
            self._nav = ActionClient(
                self, NavigateToPose, 'navigate_to_pose', callback_group=self.cb)
        self.create_service(
            Trigger, '/nav_wbc_pick/run', self._on_run, callback_group=self.cb)
        self.get_logger().info(
            'nav_wbc_pick ready. '
            'Trigger: ros2 service call /nav_wbc_pick/run std_srvs/srv/Trigger {}')

    def _on_wbc(self, msg: String):
        self._wbc = parse_wbc_status(msg.data)

    def _on_odom(self, msg: Odometry):
        self._odom_x = msg.pose.pose.position.x

    def _base_in_map(self):
        """(x, y, yaw) of base_frame in map, or None if TF is missing."""
        if self._tf is None:
            return None
        frame = self.get_parameter('frame_id').value
        base = self.get_parameter('base_frame').value
        try:
            t = self._tf.lookup_transform(
                frame, base, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5))
        except Exception:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        p = t.transform.translation
        return (p.x, p.y, yaw)

    def _wait_map_tf(self):
        deadline = time.time() + float(self.get_parameter('map_wait_s').value)
        while time.time() < deadline:
            if self._base_in_map() is not None:
                return True, ''
            time.sleep(0.2)
        return False, 'timed out waiting for map→base_link TF'

    def _goal(self, x, y, yaw):
        pose = PoseStamped()
        pose.header.frame_id = self.get_parameter('frame_id').value
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        return pose

    def _navigate_nav2(self, x, y, yaw):
        if self._nav is None:
            return False, 'nav2_msgs not installed'
        ok, reason = self._wait_map_tf()
        if not ok:
            return False, reason
        if not self._nav.wait_for_server(timeout_sec=5.0):
            return False, 'navigate_to_pose action server not up'
        goal = NavigateToPose.Goal()
        goal.pose = self._goal(x, y, yaw)
        send = self._nav.send_goal_async(goal)
        deadline = time.time() + float(self.get_parameter('nav_timeout_s').value)
        while not send.done() and time.time() < deadline:
            time.sleep(0.05)
        if not send.done():
            return False, 'Nav2 goal send timed out'
        handle = send.result()
        if handle is None or not handle.accepted:
            return False, 'Nav2 goal rejected'
        result_fut = handle.get_result_async()
        while not result_fut.done() and time.time() < deadline:
            time.sleep(0.05)
        if not result_fut.done():
            handle.cancel_goal_async()
            return False, 'Nav2 navigation timed out'
        wrapped = result_fut.result()
        status = getattr(wrapped, 'status', GoalStatus.STATUS_UNKNOWN)
        if status != GoalStatus.STATUS_SUCCEEDED:
            return False, f'Nav2 finished with status {status}'
        return True, ''

    def _drive_odom(self, target_x):
        """Park on /cmd_vel using odom x (VelocityControl URDF)."""
        speed = float(self.get_parameter('odom_speed').value)
        tol = float(self.get_parameter('odom_tol').value)
        deadline = time.time() + float(self.get_parameter('nav_timeout_s').value)
        stopped = 0
        while time.time() < deadline:
            if self._odom_x is None:
                time.sleep(0.05)
                continue
            err = float(target_x) - self._odom_x
            cmd = Twist()
            if abs(err) > tol:
                cmd.linear.x = drive_speed(err, speed, tol, 0.05, allow_reverse=True)
                stopped = 0
            else:
                stopped += 1
                if stopped >= 30:
                    self._cmd.publish(Twist())
                    return True, ''
            self._cmd.publish(cmd)
            time.sleep(0.05)
        self._cmd.publish(Twist())
        return False, f'odom drive to {target_x} timed out (x={self._odom_x})'

    def _navigate(self, x, y, yaw, *, odom_x=None):
        mode = str(self.get_parameter('approach_mode').value).lower()
        if mode == 'odom':
            if odom_x is None:
                return False, 'odom approach needs odom_x'
            return self._drive_odom(odom_x)
        if mode != 'nav2':
            return False, f'unknown approach_mode {mode!r}'
        return self._navigate_nav2(x, y, yaw)

    def _start_wbc(self):
        if not self._start_cli.wait_for_service(timeout_sec=5.0):
            return False, '/wbc/start_pick not available'
        fut = self._start_cli.call_async(Trigger.Request())
        deadline = time.time() + 10.0
        while not fut.done() and time.time() < deadline:
            time.sleep(0.05)
        if not fut.done() or fut.result() is None or not fut.result().success:
            return False, 'start_pick failed'
        return True, ''

    def _wait_place(self):
        deadline = time.time() + float(self.get_parameter('pick_timeout_s').value)
        while time.time() < deadline:
            st = self._wbc
            if st.get('done'):
                if st.get('place_ok'):
                    return True, ''
                return False, 'WBC finished without place confirmation'
            time.sleep(0.2)
        return False, 'pick timed out waiting for /wbc/status done'

    def _pick_stage(self):
        ok, reason = self._start_wbc()
        if not ok:
            return False, reason
        return self._wait_place()

    def _on_run(self, _request, response):
        with self._lock:
            if self._busy:
                response.success = False
                response.message = 'already running'
                return response
            self._busy = True
        try:
            px = float(self.get_parameter('pick_x').value)
            py = float(self.get_parameter('pick_y').value)
            pyaw = float(self.get_parameter('pick_yaw').value)
            rx = float(self.get_parameter('return_x').value)
            ry = float(self.get_parameter('return_y').value)
            ryaw = float(self.get_parameter('return_yaw').value)
            xy_tol = float(self.get_parameter('xy_tol').value)
            yaw_tol = float(self.get_parameter('yaw_tol').value)
            odom_pick = float(self.get_parameter('odom_pick_x').value)
            odom_ret = float(self.get_parameter('odom_return_x').value)
            mode = str(self.get_parameter('approach_mode').value).lower()

            def pose():
                if mode == 'odom':
                    if self._odom_x is None:
                        raise RuntimeError('no /odom yet')
                    return (self._odom_x, 0.0, 0.0)
                p = self._base_in_map()
                if p is None:
                    raise RuntimeError('no map→base_link TF (is slam_toolbox up?)')
                return p

            if mode == 'odom':
                nav_pick = lambda: self._navigate(px, py, pyaw, odom_x=odom_pick)
                nav_ret = lambda: self._navigate(rx, ry, ryaw, odom_x=odom_ret)
                arrive_goal = (odom_pick, 0.0)
                arrive_yaw = None  # odom path does not regulate yaw
            else:
                nav_pick = lambda: self._navigate(px, py, pyaw)
                nav_ret = lambda: self._navigate(rx, ry, ryaw)
                arrive_goal = (px, py)
                arrive_yaw = pyaw

            stages = {
                'navigate': nav_pick,
                'verify_arrival': arrival_check(
                    pose, arrive_goal, arrive_yaw, xy_tol, yaw_tol),
                'pick': self._pick_stage,
                'verify_place': lambda: (
                    (True, '') if self._wbc.get('place_ok')
                    else (False, 'place_ok false on /wbc/status')),
                'return': nav_ret,
            }
            tree = PickTree(**stages)
            result = tree.run()
            response.success = result.ok
            if result.ok:
                response.message = f'navigate-pick-return ok ({mode})'
            else:
                response.message = (
                    f'failed at {result.failed_stage}: {result.reason} | {tree.summary()}')
            self.get_logger().info(response.message)
            return response
        finally:
            with self._lock:
                self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = NavWbcPickNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
