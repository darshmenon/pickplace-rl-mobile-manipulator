#!/usr/bin/env python3
"""Spawn several mobile manipulators in one Gazebo world, one namespace each.

Each robot gets its own robot_state_publisher (frame_prefix <name>/), topic bridge,
controller manager (/<name>/controller_manager) and controller spawners. Pair it with
multi_robot_nav.launch.py. Not run yet: needs the rebuilt gz_ros2_control.

  ros2 launch pickplace_rl_mobile multi_robot_spawn.launch.py robots:=robot1,robot2
  ROBOT_CAMERAS=base ros2 launch ... (adds /<name>/base_cam/... topics)

Robots stand in a row along y, spacing:=2.0 m apart, starting at x:=0.
"""
import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from pickplace_rl_mobile.robot_description_ns import (
    bridge_arguments, camera_remaps, controllers_yaml, frame_prefix, namespaced_urdf)


def _resolve_uris(text):
    import re

    def pkg_uri(m):
        try:
            return 'file://%s/%s' % (get_package_share_directory(m.group(1)), m.group(2))
        except Exception:
            return m.group(0)
    return re.sub(r'package://([^/]+)/([^"\'>\s]+)', pkg_uri, text)


def _robots(context):
    names = [r for r in LaunchConfiguration('robots').perform(context).split(',') if r]
    spacing = float(LaunchConfiguration('spacing').perform(context))
    x = float(LaunchConfiguration('x').perform(context))
    camera_mode = os.environ.get('ROBOT_CAMERAS', '').strip()
    actions = []
    controllers = controllers_yaml(names)
    for i, name in enumerate(names):
        urdf = _resolve_uris(namespaced_urdf(
            name, camera_mode=camera_mode, controllers_file=controllers))
        actions += [
            Node(package='robot_state_publisher', executable='robot_state_publisher',
                 namespace=name, name='robot_state_publisher',
                 parameters=[{'robot_description': urdf, 'use_sim_time': True,
                              'frame_prefix': frame_prefix(name)}],
                 # tf2 publishes to absolute /tf; keep each robot's tree under /<name>/tf
                 remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
                 output='screen'),
            Node(package='ros_gz_bridge', executable='parameter_bridge', namespace=name,
                 name='bridge', arguments=bridge_arguments(name, camera_mode),
                 remappings=camera_remaps(name, camera_mode),
                 output='screen'),
            TimerAction(period=5.0 + 2.0 * i, actions=[Node(
                package='ros_gz_sim', executable='create', output='screen',
                arguments=['-topic', '/%s/robot_description' % name, '-name', name,
                           '-x', str(x), '-y', str(i * spacing), '-z', '0.08'])]),
            TimerAction(period=8.0 + 2.0 * i, actions=[
                Node(package='controller_manager', executable='spawner',
                     arguments=[c, '-c', '/%s/controller_manager' % name])
                for c in ('joint_state_broadcaster', 'arm_controller', 'gripper_controller')]),
        ]
    return actions


def _gz_world(context):
    """Gazebo with the Harmonic gz_ros2_control on the plugin path, plus the /clock bridge."""
    spec = importlib.util.spec_from_file_location(
        'gazebo_launch', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      'gazebo.launch.py'))
    gl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gl)
    prefix, lib = gl.resolve_gz_ros2_control_lib_dir()
    world = os.path.join(gl.get_pickplace_share_dir(), 'worlds',
                         LaunchConfiguration('world').perform(context))
    headless = LaunchConfiguration('headless').perform(context) == 'true'
    gz_args = ('-s ' if headless else '') + '-r -v 1 --physics-engine %s %s' % (
        'gz-physics-bullet-featherstone-plugin', world)
    return [
        AppendEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', lib, prepend=True),
        AppendEnvironmentVariable('LD_LIBRARY_PATH', lib, prepend=True),
        AppendEnvironmentVariable('AMENT_PREFIX_PATH', prefix, prepend=True),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments=[('gz_args', gz_args)]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robots', default_value='robot1,robot2'),
        DeclareLaunchArgument('spacing', default_value='2.0'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('world', default_value='pickplace_world.world'),
        DeclareLaunchArgument('headless', default_value='false'),
        OpaqueFunction(function=_gz_world),
        OpaqueFunction(function=_robots),
    ])
