"""Opt-in RGB-D cameras, matching UR3_ROS2_PICK_AND_PLACE's D435 + RealSense topics.

The default URDF has no camera. ROBOT_CAMERAS=base (or mast), wrist or both adds
rgbd_camera sensors (same D435-style params as that repo) and bridges them to
RealSense-style names so MoveIt octomap / get_planning_scene_server can use the cloud.

Gazebo's rgbd_camera looks along +x of its link. Point-cloud XYZ is in that NATIVE
frame (X forward), so gz_frame_id is {name}_depth_frame, not the optical frame —
same 2026-08-08 fix as intel_rgbd_cam_d435.urdf.xacro in the UR3 project.
"""

# base = global mast-style RGB-D on the chassis (MoveIt octomap + GetPlanningScene).
# wrist = eye-in-hand. both = base + wrist. mast is an alias for base.
MODES = ('base', 'wrist', 'both', 'mast')

BASE_PREFIX = 'base_cam'
WRIST_PREFIX = 'wrist_cam'

# D435 numbers from UR3_ROS2_PICK_AND_PLACE/ur_description/urdf/intel_rgbd_cam_d435.urdf.xacro
_D435_FOV = 1.5184
_D435_NEAR = 0.05
_D435_FAR = 1.5
_D435_W, _D435_H = 424, 240

_TEMPLATE = """  <link name="{name}_link" />
  <joint name="{name}_joint" type="fixed">
    <parent link="{parent}" />
    <child link="{name}_link" />
    <origin xyz="{xyz}" rpy="{rpy}" />
    {lumping}
  </joint>
  <joint name="{name}_depth_joint" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="{name}_link"/>
    <child link="{name}_depth_frame"/>
  </joint>
  <link name="{name}_depth_frame"/>
  <gazebo reference="{name}_link">
    <sensor name="{name}" type="rgbd_camera">
      <always_on>true</always_on>
      <update_rate>10.0</update_rate>
      <gz_frame_id>{name}_depth_frame</gz_frame_id>
      <topic>{topic}</topic>
      <camera>
        <horizontal_fov>{fov}</horizontal_fov>
        <image><width>{width}</width><height>{height}</height></image>
        <clip><near>{near}</near><far>{far}</far></clip>
      </camera>
      <output>
        <image>true</image>
        <depth_image>true</depth_image>
        <point_cloud>true</point_cloud>
      </output>
    </sensor>
  </gazebo>
"""

# Wrist: SDFormat otherwise lumps this fixed joint into wrist_3_link and the
# sensor publishes under the wrong gz path (UR3 wrist xacro comment).
_WRIST_LUMPING = '<gazebo><disableFixedJointLumping>true</disableFixedJointLumping></gazebo>'

# Global mast on the chassis (~0.7 m, pitched down at the bin) — same role as
# UR3 camera_head. Topic stays base_cam so MoveIt sensors_3d.yaml and
# get_planning_scene_mobile.yaml keep working without a second remapping.
_BASE = dict(name='base_cam', parent='chassis_link', xyz='0.05 0 0.70', rpy='0 0.70 0',
             topic=BASE_PREFIX, fov=_D435_FOV, near=_D435_NEAR, far=_D435_FAR,
             width=_D435_W, height=_D435_H, lumping='')
# Same tool0 mount as intel_rgbd_cam_d435_wrist.urdf.xacro
_WRIST = dict(name='wrist_cam', parent='tool0', xyz='0.06 0 0.04', rpy='0 -1.1345 3.1416',
              topic=WRIST_PREFIX, fov=_D435_FOV, near=_D435_NEAR, far=_D435_FAR,
              width=_D435_W, height=_D435_H, lumping=_WRIST_LUMPING)


def _normalize_mode(mode):
    """mast is an alias for the global base mast camera (same topics as base)."""
    return 'base' if mode == 'mast' else mode


def _prefixes(mode):
    _check(mode)
    mode = _normalize_mode(mode)
    return {'base': [BASE_PREFIX], 'wrist': [WRIST_PREFIX],
            'both': [BASE_PREFIX, WRIST_PREFIX]}[mode]


def camera_topics(mode):
    """Colour image topics after the RealSense-style remap."""
    return [f'{p}/color/image_raw' for p in _prefixes(mode)]


def depth_topics(mode):
    return [f'{p}/depth/image_rect_raw' for p in _prefixes(mode)]


def camera_info_topics(mode):
    return [f'{p}/depth/camera_info' for p in _prefixes(mode)]


def points_topics(mode):
    return [f'{p}/depth/color/points' for p in _prefixes(mode)]


def bridge_arguments(mode, points=False):
    """parameter_bridge args: Gazebo names. Remap to RealSense names via bridge_remappings."""
    args = []
    for p in _prefixes(mode):
        args.append(f'/{p}/image@sensor_msgs/msg/Image[gz.msgs.Image')
        args.append(f'/{p}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image')
        args.append(f'/{p}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo')
        if points:
            args.append(f'/{p}/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked')
    return args


def bridge_remappings(mode, points=False):
    """Same remaps as ur_gazebo/launch/ur.gazebo.launch.py (image_bridge + ros_gz_bridge.yaml)."""
    maps = []
    for p in _prefixes(mode):
        maps.append((f'/{p}/image', f'/{p}/color/image_raw'))
        maps.append((f'/{p}/depth_image', f'/{p}/depth/image_rect_raw'))
        maps.append((f'/{p}/camera_info', f'/{p}/depth/camera_info'))
        if points:
            maps.append((f'/{p}/points', f'/{p}/depth/color/points'))
    return maps


def _check(mode):
    if mode not in MODES:
        raise ValueError(f'ROBOT_CAMERAS={mode!r} is not one of {MODES}')


def add_cameras(urdf, mode):
    """The URDF text with the RGB-D cameras of `mode` added just before the closing robot tag."""
    _check(mode)
    mode = _normalize_mode(mode)
    specs = {'base': [_BASE], 'wrist': [_WRIST], 'both': [_BASE, _WRIST]}[mode]
    for spec in specs:
        if f'<link name="{spec["parent"]}"' not in urdf:
            raise ValueError(f'no link {spec["parent"]} in the URDF')
        if f'name="{spec["name"]}_link"' in urdf:
            raise ValueError(f'{spec["name"]} is already in the URDF')
    end = urdf.rfind('</robot>')
    if end < 0:
        raise ValueError('no closing robot tag in the URDF')
    return urdf[:end] + ''.join(_TEMPLATE.format(**s) for s in specs) + urdf[end:]
