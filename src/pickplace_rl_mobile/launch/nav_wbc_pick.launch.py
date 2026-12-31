#!/usr/bin/env python3
"""Nav2 + gated WBC navigate-then-pick (PickTree hand-over).

  # Terminal 1: Gazebo + global base cam + WBC idle until /wbc/start_pick
  export ROBOT_CAMERAS=base ROBOT_CAMERAS_POINTS=1
  ros2 launch pickplace_rl_mobile wbc_pickplace.launch.py \\
      wait_for_start:=true world:=pickplace_world_nav.world headless:=true

  # Terminal 2: slam_toolbox + Nav2 + task node (+ MoveIt by default)
  ros2 launch pickplace_rl_mobile nav_wbc_pick.launch.py

  # Terminal 3
  ros2 service call /nav_wbc_pick/run std_srvs/srv/Trigger {}

  Pass moveit:=false to skip move_group / octomap.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _task(context, *args, **kwargs):
    return [Node(
        package='pickplace_rl_mobile',
        executable='nav_wbc_pick',
        name='nav_wbc_pick',
        output='screen',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time').perform(context) == 'true',
            'pick_x': float(LaunchConfiguration('pick_x').perform(context)),
            'pick_y': float(LaunchConfiguration('pick_y').perform(context)),
            'return_x': float(LaunchConfiguration('return_x').perform(context)),
            'return_y': float(LaunchConfiguration('return_y').perform(context)),
            'xy_tol': 0.05,
            'yaw_tol': 0.10,
            'frame_id': 'map',
            'base_frame': 'base_link',
            'approach_mode': LaunchConfiguration('approach_mode').perform(context),
            'odom_pick_x': float(LaunchConfiguration('odom_pick_x').perform(context)),
            'odom_return_x': float(LaunchConfiguration('odom_return_x').perform(context)),
        }],
    )]


def generate_launch_description():
    pkg = get_package_share_directory('pickplace_rl_mobile')
    use_sim_time = LaunchConfiguration('use_sim_time')
    nav_map = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'nav_map.launch.py')),
        launch_arguments={'use_sim_time': use_sim_time}.items())
    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('moveit_config'),
            'launch', 'move_group.launch.py')),
        condition=IfCondition(LaunchConfiguration('moveit')),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'use_rviz': 'false',
        }.items())

    actions = [
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'moveit', default_value='true',
            description='Also start move_group (octomap + /apply_planning_scene)'),
        # With online slam here, map≈odom≈world: spawn is map -0.8, WBC park is map 0.
        DeclareLaunchArgument('pick_x', default_value='0.0'),
        DeclareLaunchArgument('pick_y', default_value='0.0'),
        DeclareLaunchArgument('return_x', default_value='-0.8'),
        DeclareLaunchArgument('return_y', default_value='0.0'),
        DeclareLaunchArgument(
            'approach_mode', default_value='nav2',
            description='nav2 | odom (drive_to on /cmd_vel when Nav2 is too slow)'),
        DeclareLaunchArgument(
            'odom_pick_x', default_value='0.0',
            description='odom x for approach_mode:=odom pick park'),
        DeclareLaunchArgument(
            'odom_return_x', default_value='-0.8',
            description='odom x for approach_mode:=odom return'),
    ]
    fastdds_xml = os.path.join(pkg, 'config', 'fastdds_no_shm.xml')
    if not os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE') and os.path.isfile(fastdds_xml):
        actions.append(
            SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_xml))
    actions.extend([nav_map, move_group, OpaqueFunction(function=_task)])
    return LaunchDescription(actions)
