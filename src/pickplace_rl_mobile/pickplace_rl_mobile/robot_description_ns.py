"""Robot description for one robot of several: namespaced topics and prefixed frames.

Link and joint names stay as they are (Gazebo does not allow a slash in them).
Frame prefixes are applied in two places: robot_state_publisher with
``frame_prefix:=<name>/`` for the TF tree, and here for the frames and topics that the
Gazebo plugins publish themselves (odometry, lidar, joint states, cmd_vel).

Also here: a per-robot controller parameter file (controller_manager under /<name>) and the
camera bridge arguments with the namespace.

Usage:
  python3 -m pickplace_rl_mobile.robot_description_ns robot1 > robot1.urdf
"""
import copy
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml


def _default_urdf():
    here = os.path.dirname(os.path.abspath(__file__))
    source = os.path.join(here, '..', 'urdf', 'mobile_ur3.urdf')
    if os.path.exists(source):
        return source
    # installed: the module is under dist-packages, the URDF under the package share dir
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('pickplace_rl_mobile'), 'urdf',
                        'mobile_ur3.urdf')


def controllers_yaml(names, src=None, out_dir=None):
    """Write one parameter file holding /<name>/<node> keys for every robot in names.

    One file for all, because gz_ros2_control puts each plugin's parameter file into the global
    arguments of one shared context: the last robot spawned replaces the others', and controllers
    loaded after that read their parameters from it.
    """
    if src is None:
        from ament_index_python.packages import get_package_share_directory
        src = os.path.join(get_package_share_directory('moveit_config'), 'config',
                           'ros2_controllers.yaml')
    with open(src) as f:
        params = yaml.safe_load(f)
    # deepcopy: shared objects would be dumped as YAML aliases, which rcl cannot parse
    merged = {'/%s/%s' % (name, node): copy.deepcopy(v)
              for name in names for node, v in params.items()}
    out = os.path.join(out_dir or tempfile.mkdtemp(prefix='ctrl_'), 'multi_robot_controllers.yaml')
    with open(out, 'w') as f:
        yaml.safe_dump(merged, f)
    return out


def bridge_arguments(name, camera_mode=''):
    """parameter_bridge arguments for one robot (Gazebo topics are /<name>/...)."""
    args = [
        '/%s/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' % name,
        '/%s/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry' % name,
        '/%s/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' % name,
        '/%s/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V' % name,
        '/%s/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model' % name,
    ]
    if camera_mode:
        from pickplace_rl_mobile.robot_cameras import bridge_arguments as cam_args
        for a in cam_args(camera_mode):
            args.append('/%s%s' % (name, a))
    return args


def camera_remaps(name, camera_mode=''):
    """RealSense-style names for the bridged camera topics, under /<name>."""
    if not camera_mode:
        return []
    from pickplace_rl_mobile.robot_cameras import bridge_remappings
    return [('/%s%s' % (name, a), '/%s%s' % (name, b)) for a, b in bridge_remappings(camera_mode)]


def namespaced_urdf(name, urdf_path=None, camera_mode='', controllers_file=None):
    """Return the URDF text with topics under /<name> and published frames <name>/..."""
    with open(urdf_path or _default_urdf(), 'r') as f:
        text = f.read()
    if camera_mode:
        from pickplace_rl_mobile.robot_cameras import add_cameras
        text = add_cameras(text, camera_mode)
    root = ET.fromstring(text)
    root.set('name', name)

    def set_text(elem, tag, fn):
        for e in elem.iter(tag):
            e.text = fn((e.text or '').strip())

    for plugin in root.iter('plugin'):
        pname = plugin.get('name', '')
        if pname.endswith('DiffDrive'):
            set_text(plugin, 'topic', lambda t: '/%s%s' % (name, t if t.startswith('/') else '/' + t))
        elif pname.endswith('OdometryPublisher'):
            set_text(plugin, 'odom_frame', lambda t: '%s/%s' % (name, t))
            set_text(plugin, 'robot_base_frame', lambda t: '%s/%s' % (name, t))
            set_text(plugin, 'odom_topic', lambda t: '/%s%s' % (name, t))
            set_text(plugin, 'tf_topic', lambda t: '/%s%s' % (name, t))
        elif pname.endswith('JointStatePublisher'):
            set_text(plugin, 'topic', lambda t: '/%s%s' % (name, t))
        elif pname.endswith('GazeboSimROS2ControlPlugin'):
            if controllers_file:
                set_text(plugin, 'parameters', lambda t: controllers_file)
            ros = plugin.find('ros')
            if ros is not None:
                ns = ET.SubElement(ros, 'namespace')
                ns.text = '/' + name
                set_text(ros, 'remapping', lambda t: t.replace(
                    '/controller_manager/robot_description:=/robot_description',
                    '/%s/controller_manager/robot_description:=/%s/robot_description'
                    % (name, name)))
    for sensor in root.iter('sensor'):
        set_text(sensor, 'gz_frame_id', lambda t: '%s/%s' % (name, t))
        set_text(sensor, 'topic', lambda t: '/%s/%s' % (name, t.lstrip('/')))
    return ET.tostring(root, encoding='unicode')


def frame_prefix(name):
    return name + '/'


if __name__ == '__main__':
    if len(sys.argv) != 2 or not re.match(r'^[A-Za-z]\w*$', sys.argv[1]):
        sys.exit('usage: python3 -m pickplace_rl_mobile.robot_description_ns <name>')
    print(namespaced_urdf(sys.argv[1]))
