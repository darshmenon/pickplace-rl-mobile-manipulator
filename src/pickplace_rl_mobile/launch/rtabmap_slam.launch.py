#!/usr/bin/env python3
"""Visual SLAM with RTAB-Map on the base RGB-D camera (not yet run in Gazebo).

Run next to gazebo.launch.py started with ROBOT_CAMERAS=base so these topics and tf exist:
/base_cam/color/image_raw, /base_cam/depth/image_rect_raw, /base_cam/depth/camera_info, /odom.

  ros2 launch pickplace_rl_mobile rtabmap_slam.launch.py
  ros2 launch pickplace_rl_mobile rtabmap_slam.launch.py localization:=true   # reuse the saved map

The database is saved to ~/.ros/rtabmap_pickplace.db. Score the trajectory with slam_score.
"""  # noqa: E501

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    localization = LaunchConfiguration('localization')
    params = {
        'frame_id': 'base_link',
        'odom_frame_id': 'odom',
        'subscribe_depth': True,
        'approx_sync': True,
        'use_sim_time': use_sim_time,
        'database_path': '~/.ros/rtabmap_pickplace.db',
        # indoor, small camera: keep the map light so it fits this machine
        'Mem/IncrementalMemory': 'true',
        'Rtabmap/DetectionRate': '2',
        'Vis/MinInliers': '15',
        'RGBD/NeighborLinkRefining': 'true',
    }
    # the optical relay republishes the camera topics with an optical frame (z forward)
    remaps = [('rgb/image', '/base_cam_optical/color/image_raw'),
              ('depth/image', '/base_cam_optical/depth/image_rect_raw'),
              ('rgb/camera_info', '/base_cam_optical/depth/camera_info'),
              ('odom', '/odom')]
    optical_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', output='screen',
        # x y z yaw pitch roll parent child: link looks along +x, optical looks along +z
        arguments=['0', '0', '0', '-1.5708', '0', '-1.5708',
                   'base_cam_depth_frame', 'base_cam_optical_frame'],
        parameters=[{'use_sim_time': use_sim_time}])
    relay = ExecuteProcess(
        cmd=['python3', '-m', 'pickplace_rl_mobile.optical_frame_relay', '--camera', 'base_cam',
             '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('localization', default_value='false'),
        optical_tf,
        relay,
        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', output='screen',
             parameters=[params], remappings=remaps,
             arguments=['--delete_db_on_start'], condition=_unless(localization)),
        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', output='screen',
             parameters=[dict(params, **{'Mem/IncrementalMemory': 'false',
                                         'Mem/InitWMWithAllNodes': 'true'})],
             remappings=remaps, condition=_if(localization)),
    ])


def _if(arg):
    from launch.conditions import IfCondition
    return IfCondition(arg)


def _unless(arg):
    from launch.conditions import UnlessCondition
    return UnlessCondition(arg)
