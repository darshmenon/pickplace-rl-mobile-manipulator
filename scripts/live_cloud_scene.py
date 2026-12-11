#!/usr/bin/env python3
"""Live 1 Hz GetPlanningScene → ApplyPlanningScene from the base mast RGB-D cloud.

  ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 \\
    ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py
  ros2 launch pickplace_rl_mobile cloud_collision.launch.py
  ros2 launch moveit_config move_group.launch.py use_rviz:=false use_sim_time:=true
  python3 scripts/live_cloud_scene.py --hz 1 --shape box --dims 0.065 0.065 0.065
"""
import argparse
import time

import rclpy
from moveit_msgs.msg import PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from ur_interfaces.srv import GetPlanningScene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='box', choices=('box', 'cylinder'))
    ap.add_argument('--dims', type=float, nargs='+', default=[0.065, 0.065, 0.065])
    ap.add_argument('--hz', type=float, default=1.0)
    ap.add_argument('--timeout', type=float, default=5.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node('live_cloud_scene')
    get_cli = node.create_client(GetPlanningScene, '/get_planning_scene_ur')
    apply_cli = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    if not get_cli.wait_for_service(timeout_sec=20.0):
        raise SystemExit('no /get_planning_scene_ur: launch cloud_collision.launch.py')
    period = 1.0 / max(args.hz, 0.1)
    node.get_logger().info(f'live scene at {args.hz} Hz')
    try:
        while rclpy.ok():
            req = GetPlanningScene.Request()
            req.target_shape = args.shape
            req.target_dimensions = list(args.dims)
            fut = get_cli.call_async(req)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=args.timeout)
            result = fut.result()
            if result is None or not result.success:
                node.get_logger().warn('GetPlanningScene missed', throttle_duration_sec=5.0)
            elif apply_cli.wait_for_service(timeout_sec=0.5):
                scene = PlanningScene(is_diff=True)
                scene.world = result.scene_world
                afut = apply_cli.call_async(ApplyPlanningScene.Request(scene=scene))
                rclpy.spin_until_future_complete(node, afut, timeout_sec=args.timeout)
                n = len(result.scene_world.collision_objects)
                node.get_logger().info(f'applied {n} objects', throttle_duration_sec=2.0)
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
