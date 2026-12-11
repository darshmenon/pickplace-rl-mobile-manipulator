#!/usr/bin/env python3
"""Ask the UR3 GetPlanningScene server for collision objects and push them into MoveIt.

Same service as the table-top pick-and-place (`/get_planning_scene_ur`): it crops the
RGB-D cloud, fits a support plane, clusters the rest, and returns box/cylinder
CollisionObjects. This script applies that PlanningSceneWorld to move_group.

  ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py
  ros2 launch pickplace_rl_mobile cloud_collision.launch.py
  python3 scripts/cloud_to_collision.py --shape box --dims 0.065 0.065 0.065
"""
import argparse

import rclpy
from moveit_msgs.msg import PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from ur_interfaces.srv import GetPlanningScene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='box', choices=('box', 'cylinder'))
    ap.add_argument('--dims', type=float, nargs='+', default=[0.065, 0.065, 0.065],
                    help='target size in metres (box: xyz, cylinder: radius height)')
    ap.add_argument('--timeout', type=float, default=20.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node('cloud_to_collision')
    get_cli = node.create_client(GetPlanningScene, '/get_planning_scene_ur')
    apply_cli = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    if not get_cli.wait_for_service(timeout_sec=args.timeout):
        raise SystemExit('no /get_planning_scene_ur: launch cloud_collision.launch.py')
    req = GetPlanningScene.Request()
    req.target_shape = args.shape
    req.target_dimensions = list(args.dims)
    fut = get_cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=args.timeout)
    result = fut.result()
    if result is None or not result.success:
        raise SystemExit('GetPlanningScene failed (no cloud yet, or segmentation missed)')
    n = len(result.scene_world.collision_objects)
    print(f'segmented {n} objects, target={result.target_object_id!r} '
          f'support={result.support_surface_id!r}')
    for obj in result.scene_world.collision_objects:
        print(f'  {obj.id} frame={obj.header.frame_id}')

    if apply_cli.wait_for_service(timeout_sec=3.0):
        scene = PlanningScene(is_diff=True)
        scene.world = result.scene_world
        afut = apply_cli.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(node, afut, timeout_sec=args.timeout)
        ok = afut.result() is not None and afut.result().success
        print(f'applied to MoveIt: {"ok" if ok else "FAILED"}')
        if not ok:
            raise SystemExit(1)
    else:
        print('move_group /apply_planning_scene not up; objects not applied')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
