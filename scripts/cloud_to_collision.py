#!/usr/bin/env python3
"""Ask the UR3 GetPlanningScene server for collision objects and push them into MoveIt.

Same service as the table-top pick-and-place (`/get_planning_scene_ur`): it crops the
RGB-D cloud from the global base mast camera (`/base_cam/depth/color/points`), fits a
support plane, clusters the rest, and returns box/cylinder CollisionObjects. This script
applies that PlanningSceneWorld to move_group.

  ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 \\
    ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py
  ros2 launch pickplace_rl_mobile cloud_collision.launch.py
  python3 scripts/cloud_to_collision.py --shape box --dims 0.065 0.065 0.065
  python3 scripts/cloud_to_collision.py --rate 1.0   # live 1 Hz refresh
"""
import argparse
import time

import rclpy
from moveit_msgs.msg import PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from ur_interfaces.srv import GetPlanningScene


def _once(node, get_cli, apply_cli, shape, dims, timeout):
    req = GetPlanningScene.Request()
    req.target_shape = shape
    req.target_dimensions = list(dims)
    fut = get_cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
    result = fut.result()
    if result is None or not result.success:
        return False, 'GetPlanningScene failed (no cloud yet, or segmentation missed)'
    n = len(result.scene_world.collision_objects)
    lines = [f'segmented {n} objects, target={result.target_object_id!r} '
             f'support={result.support_surface_id!r}']
    for obj in result.scene_world.collision_objects:
        lines.append(f'  {obj.id} frame={obj.header.frame_id}')

    if not apply_cli.wait_for_service(timeout_sec=3.0):
        return False, 'move_group /apply_planning_scene not up; objects not applied\n' + '\n'.join(lines)

    scene = PlanningScene(is_diff=True)
    scene.world = result.scene_world
    afut = apply_cli.call_async(ApplyPlanningScene.Request(scene=scene))
    rclpy.spin_until_future_complete(node, afut, timeout_sec=timeout)
    ok = afut.result() is not None and afut.result().success
    lines.append(f'applied to MoveIt: {"ok" if ok else "FAILED"}')
    return ok, '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='box', choices=('box', 'cylinder'))
    ap.add_argument('--dims', type=float, nargs='+', default=[0.065, 0.065, 0.065],
                    help='target size in metres (box: xyz, cylinder: radius height)')
    ap.add_argument('--timeout', type=float, default=20.0)
    ap.add_argument('--rate', type=float, default=0.0,
                    help='if >0, refresh the scene at this Hz (live MoveIt update)')
    args = ap.parse_args()

    rclpy.init()
    node = Node('cloud_to_collision')
    get_cli = node.create_client(GetPlanningScene, '/get_planning_scene_ur')
    apply_cli = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    if not get_cli.wait_for_service(timeout_sec=args.timeout):
        raise SystemExit('no /get_planning_scene_ur: launch cloud_collision.launch.py')

    if args.rate <= 0:
        ok, msg = _once(node, get_cli, apply_cli, args.shape, args.dims, args.timeout)
        print(msg)
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit(0 if ok else 1)

    period = 1.0 / args.rate
    print(f'live scene update at {args.rate} Hz (Ctrl-C to stop)')
    try:
        while rclpy.ok():
            t0 = time.time()
            ok, msg = _once(node, get_cli, apply_cli, args.shape, args.dims, args.timeout)
            print(msg)
            if not ok:
                print('(retrying)')
            dt = time.time() - t0
            time.sleep(max(0.0, period - dt))
    except KeyboardInterrupt:
        print('stopped')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
