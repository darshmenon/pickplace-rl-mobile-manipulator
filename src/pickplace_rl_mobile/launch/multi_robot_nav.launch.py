#!/usr/bin/env python3
"""Nav2 for several robots, one namespace each (not yet run: needs two spawned robots).

This starts the navigation stack per robot, with a copy of config/nav2_params.yaml whose frames
become robot1/base_link, robot1/odom and whose /odom and /scan become /robot1/odom, /robot1/scan.
Spawning two robots with those frames and topics (a robot description with frame prefixes) does
not exist in this package yet.

  ros2 launch pickplace_rl_mobile multi_robot_nav.launch.py robots:=robot1,robot2
"""  # noqa: E501

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import PushRosNamespace


def _per_robot_params(path, name):
    """Copy the Nav2 params with this robot's frame prefix and absolute topics rewritten.

    base_link and odom become name/base_link and name/odom; /odom and /scan become /name/odom and
    /name/scan. The map frame stays shared between robots.
    """
    frames = {'base_link': f'{name}/base_link', 'odom': f'{name}/odom'}
    topics = {'/odom': f'/{name}/odom', '/scan': f'/{name}/scan'}

    def fix(node):
        if isinstance(node, dict):
            return {k: fix(v) for k, v in node.items()}
        if isinstance(node, list):
            return [fix(v) for v in node]
        if isinstance(node, str):
            return frames.get(node, topics.get(node, node))
        return node

    with open(path) as f:
        params = fix(yaml.safe_load(f))
    out = os.path.join(tempfile.mkdtemp(prefix='nav2_'), f'{name}_params.yaml')
    with open(out, 'w') as f:
        yaml.safe_dump(params, f)
    return out


def _robots(context):
    pkg = get_package_share_directory('pickplace_rl_mobile')
    nav_launch = os.path.join(get_package_share_directory('nav2_bringup'), 'launch',
                              'navigation_launch.py')
    groups = []
    for name in [r for r in LaunchConfiguration('robots').perform(context).split(',') if r]:
        groups.append(GroupAction([
            PushRosNamespace(name),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav_launch),
                launch_arguments={'use_sim_time': 'true', 'namespace': name,
                                  'use_namespace': 'true',
                                  'params_file': _per_robot_params(
                                      os.path.join(pkg, 'config', 'nav2_params.yaml'), name)
                                  }.items())]))
    return groups


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robots', default_value='robot1,robot2'),
        OpaqueFunction(function=_robots),
    ])
