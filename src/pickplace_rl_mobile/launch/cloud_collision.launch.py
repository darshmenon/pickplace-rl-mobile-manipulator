#!/usr/bin/env python3
"""RGB-D point cloud → MoveIt collision objects (same node as the UR3 pick-and-place).

Gazebo must already be publishing the cloud from the global base mast camera:

  ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1 \\
    ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py

Then:

  ros2 launch pickplace_rl_mobile cloud_collision.launch.py

That starts ur_mtc_pick_place_demo's get_planning_scene_server on
/base_cam/depth/color/points and /base_cam/color/image_raw. Call it with:

  python3 scripts/cloud_to_collision.py --shape box --dims 0.065 0.065 0.065
  python3 scripts/cloud_to_collision.py --rate 1.0   # live 1 Hz ApplyPlanningScene

MoveIt also builds a live octomap from the same cloud when move_group is up
(config/sensors_3d.yaml). Use --rate for clustered boxes instead of (or with) octomap.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('pickplace_rl_mobile')
    yaml_path = os.path.join(pkg, 'config', 'get_planning_scene_mobile.yaml')
    use_sim_time = LaunchConfiguration('use_sim_time')
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use the Gazebo /clock'),
        Node(
            package='ur_mtc_pick_place_demo',
            executable='get_planning_scene_server',
            name='get_planning_scene_server',
            output='screen',
            parameters=[yaml_path, {'use_sim_time': use_sim_time}],
        ),
    ])
