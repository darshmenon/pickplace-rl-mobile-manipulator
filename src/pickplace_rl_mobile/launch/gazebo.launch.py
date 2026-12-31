#!/usr/bin/env python3

import os
import re
from launch import LaunchDescription
from launch.actions import (  # noqa: E501
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def resolve_package_uris(urdf_str):
    """Resolve package references so Gazebo can load meshes and controller params."""
    def replace_package_uri(match):
        pkg = match.group(1)
        rel = match.group(2)
        try:
            share = get_package_share_directory(pkg)
            return f'file://{share}/{rel}'
        except Exception:
            return match.group(0)

    def replace_find(match):
        pkg = match.group(1)
        try:
            return get_package_share_directory(pkg)
        except Exception:
            return match.group(0)

    urdf_str = re.sub(r'package://([^/]+)/([^"\'>\s]+)', replace_package_uri, urdf_str)
    return re.sub(r'\$\(find\s+([^)]+)\)', replace_find, urdf_str)


def resolve_gz_ros2_control_lib_dir():
    """Locate the Harmonic-compatible gz_ros2_control build.

    ROS Humble's default gz_ros2_control doesn't support the Gazebo Harmonic
    system-plugin ABI this project needs, so it's built in a sibling
    workspace rather than this one. Checks an env override first, then the
    conventional sibling-workspace location relative to the real user's home
    directory (portable across machines/usernames). Uses ORIGINAL_HOME over
    plain HOME/expanduser('~') because run_rl_training.sh sandboxes HOME to a
    throwaway runtime dir for headless training, which would otherwise point
    this at a directory that never existed. Fails loudly with a clear fix
    instead of silently pointing Gazebo at a missing path.
    """
    override = os.environ.get('GZ_ROS2_CONTROL_INSTALL_DIR')
    candidates = [override] if override else []
    home = os.environ.get('ORIGINAL_HOME') or os.path.expanduser('~')
    candidates.append(os.path.join(home, 'UR3_ROS2_PICK_AND_PLACE', 'install', 'gz_ros2_control'))
    for prefix in candidates:
        lib_dir = os.path.join(prefix, 'lib')
        if os.path.isdir(lib_dir):
            return prefix, lib_dir
    raise RuntimeError(
        "Could not find a Harmonic-compatible gz_ros2_control install (checked "
        f"{candidates}). Set GZ_ROS2_CONTROL_INSTALL_DIR to its install prefix "
        "(the directory containing lib/)."
    )


def get_pickplace_share_dir():
    """Resolve the active pickplace package share dir without trusting a stale ament entry."""
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    source_share = os.path.dirname(launch_dir)
    if os.path.exists(os.path.join(source_share, 'urdf', 'mobile_ur3.urdf')):
        return source_share
    return get_package_share_directory('pickplace_rl_mobile')


def _make_gz_sim(context):
    """Resolve the world file and Gazebo launch args at runtime, since the
    'world' launch argument isn't available until the context is live."""
    pkg_dir = get_pickplace_share_dir()
    world_name = LaunchConfiguration('world').perform(context)
    world_path = os.path.join(pkg_dir, 'worlds', world_name)
    headless_value = LaunchConfiguration('headless').perform(context)

    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')
    physics_flag = f"--physics-engine {LaunchConfiguration('physics').perform(context)}"
    gz_args = (
        f'-s -r -v 1 {physics_flag} {world_path}' if headless_value == 'true'
        else f'-r -v 1 {physics_flag} {world_path}'
    )
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments=[('gz_args', gz_args)],
    )
    return [gz_sim]


def generate_launch_description():

    headless_arg = DeclareLaunchArgument(
        'headless', default_value='false',
        description='Run Gazebo headless (no GUI) for faster training fps'
    )
    world_arg = DeclareLaunchArgument(
        'world', default_value='pickplace_world.world',
        description='World SDF filename under worlds/ (e.g. pickplace_world.world, '
        'pickplace_world_obstacles.world, pickplace_world_clutter.world, '
        'pickplace_world_warehouse.world — same task objects, warehouse dressing '
        'for demos/screenshots; slower to load, avoid for training)'
    )

    pkg_dir = get_pickplace_share_dir()
    urdf_path = os.path.join(pkg_dir, 'urdf', os.environ.get('MOBILE_UR3_URDF', 'mobile_ur3.urdf'))
    ur_description_share = get_package_share_directory('ur_description')
    robotiq_share = get_package_share_directory('robotiq_2f_85_gripper_visualization')
    harmonic_gz_control_prefix, harmonic_gz_control_lib = resolve_gz_ros2_control_lib_dir()

    with open(urdf_path, 'r') as f:
        raw_urdf = f.read()
    # opt-in gripper variant: FIXED_PAD_ANGLE=<rad> fixes the finger pad joints (see pad_joints.py)
    pad_angle = os.environ.get('FIXED_PAD_ANGLE', '').strip()
    if pad_angle:
        from pickplace_rl_mobile.pad_joints import fix_pad_joints
        raw_urdf = fix_pad_joints(raw_urdf, float(pad_angle))

    # opt-in RGB-D cameras: ROBOT_CAMERAS=base, wrist or both (see robot_cameras.py)
    # ROBOT_CAMERAS_POINTS=1 also bridges the organised point cloud (heavier).
    camera_mode = os.environ.get('ROBOT_CAMERAS', '').strip()
    camera_topics = []
    camera_remaps = []
    if camera_mode:
        from pickplace_rl_mobile.robot_cameras import (
            add_cameras, bridge_arguments, bridge_remappings)
        raw_urdf = add_cameras(raw_urdf, camera_mode)
        want_points = os.environ.get('ROBOT_CAMERAS_POINTS', '').strip() in ('1', 'true', 'yes')
        camera_topics = bridge_arguments(camera_mode, points=want_points)
        camera_remaps = bridge_remappings(camera_mode, points=want_points)

    # Resolve package:// URIs to absolute paths for robot_state_publisher and Gazebo
    robot_description = resolve_package_uris(raw_urdf)

    # Also set GZ_SIM_RESOURCE_PATH so Gazebo can find model:// and package:// assets
    resource_share_dirs = [
        os.path.join(ur_description_share, '..'),
        os.path.join(robotiq_share, '..'),
    ]
    try:
        # ur_gazebo vendors the AWS RoboMaker warehouse/residential model set under
        # <share>/models — only needed by worlds/pickplace_world_warehouse.world's
        # model:// includes, but harmless to add unconditionally for every world.
        # Unlike ur_description/robotiq above, GZ_SIM_RESOURCE_PATH needs the
        # models/ dir itself here, not its parent (see the working reference in
        # ur_gazebo/launch/ur.gazebo.launch.py's own gazebo_models_path).
        ur_gazebo_share = get_package_share_directory('ur_gazebo')
        resource_share_dirs.append(os.path.join(ur_gazebo_share, 'models'))
    except Exception:
        pass
    set_gz_resource_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        ':'.join(resource_share_dirs)
    )
    set_gz_control_plugin_path = AppendEnvironmentVariable(
        'GZ_SIM_SYSTEM_PLUGIN_PATH',
        harmonic_gz_control_lib,
        prepend=True,
    )
    set_gz_control_library_path = AppendEnvironmentVariable(
        'LD_LIBRARY_PATH',
        harmonic_gz_control_lib,
        prepend=True,
    )
    set_gz_control_ament_path = AppendEnvironmentVariable(
        'AMENT_PREFIX_PATH',
        harmonic_gz_control_prefix,
        prepend=True,
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen'
    )

    # Spawn from /robot_description topic.
    # z=0.08 matches wheel collision radius so wheels rest on ground correctly.
    # a slow-loading world (rendering sensors) needs the robot spawned later: SPAWN_DELAY=20
    spawn_delay = float(os.environ.get('SPAWN_DELAY', '5.0'))
    spawn_robot = TimerAction(
        period=spawn_delay,
        actions=[
            Node(
                package='ros_gz_sim',
                executable='create',
                arguments=[
                    '-topic', '/robot_description',
                    '-name', 'mobile_ur3',
                    '-allow_renaming', 'true',
                    '-x', LaunchConfiguration('spawn_x'),
                    '-y', '0.0',
                    '-z', '0.08',
                ],
                output='screen'
            )
        ]
    )

    # Controller Spawners
    jsb_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster']
    )
    arm_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller']
    )
    gripper_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller']
    )

    spawners = TimerAction(
        period=spawn_delay + 3.0,
        actions=[jsb_spawner, arm_spawner, gripper_spawner]
    )

    # Nav2 publishes /cmd_vel. Small yaw commands sit under the VelocityControl
    # deadband, so cmd_vel_boost republishes a plant command the chassis tracks.
    cmd_vel_boost = Node(
        package='pickplace_rl_mobile',
        executable='cmd_vel_boost',
        name='cmd_vel_boost',
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            # simulated time for slam_toolbox and Nav2
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/shoulder_pan_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/shoulder_lift_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/elbow_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/wrist_1_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/wrist_2_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/wrist_3_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/finger_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            # Side camera for visual verification (other camera/lidar bridges stay off during RL
            # training)
            '/verify_cam@sensor_msgs/msg/Image[gz.msgs.Image',
            # lidar, for SLAM and Nav2 (needs the sensors system)
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            # Dynamic TF only (OdometryPublisher odom→dummy_root). Do not bridge
            # /tf_static: Gazebo publishes VOLATILE durability and breaks
            # TRANSIENT_LOCAL subscribers (tf2, Nav2, MoveIt). robot_state_publisher
            # already owns URDF static frames with the correct QoS.
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            *camera_topics,
            # World dynamic poses — all models including pickup_object
            '/world/pickplace_world/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
        remappings=[('/cmd_vel', '/cmd_vel_plant'), *camera_remaps],
        output='screen'
    )

    # Avoid FastDDS SHM port lock storms when many nodes share one domain.
    fastdds_xml = os.path.join(pkg_dir, 'config', 'fastdds_no_shm.xml')
    env_actions = []
    if not os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE') and os.path.isfile(fastdds_xml):
        env_actions.append(
            SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_xml))

    return LaunchDescription([
        headless_arg,
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('physics', default_value='gz-physics-bullet-featherstone-plugin'),
        world_arg,
        *env_actions,
        set_gz_resource_path,
        set_gz_control_plugin_path,
        set_gz_control_library_path,
        set_gz_control_ament_path,
        OpaqueFunction(function=_make_gz_sim),
        robot_state_publisher,
        spawn_robot,
        spawners,
        cmd_vel_boost,
        bridge,
    ])
