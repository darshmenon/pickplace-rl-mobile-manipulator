"""Opt-in RGB cameras for the Gazebo robot, a base camera and a wrist camera.

The default URDF has no camera, so training renders nothing extra. ROBOT_CAMERAS=base, wrist or
both makes gazebo.launch.py add them to the URDF text and bridge their images. A Gazebo camera
looks along +x of its link. The base camera sits at the front of the chassis, pitched down so the
platform ahead is in view. The wrist camera is fixed to tool0 beside the gripper and looks along
tool0 +z, the approach direction, so the cube is in view during the descent.
"""

MODES = ('base', 'wrist', 'both')
BASE_TOPIC = 'base_cam/image_raw'
WRIST_TOPIC = 'wrist_cam/image_raw'

_TEMPLATE = """  <link name="{name}_link" />
  <joint name="{name}_joint" type="fixed">
    <parent link="{parent}" />
    <child link="{name}_link" />
    <origin xyz="{xyz}" rpy="{rpy}" />
  </joint>
  <gazebo reference="{name}_link">
    <sensor name="{name}" type="camera">
      <gz_frame_id>{name}_link</gz_frame_id>
      <update_rate>10.0</update_rate>
      <always_on>true</always_on>
      <topic>{topic}</topic>
      <camera>
        <horizontal_fov>{fov}</horizontal_fov>
        <image><width>320</width><height>240</height><format>R8G8B8</format></image>
        <clip><near>{near}</near><far>3</far></clip>
      </camera>
    </sensor>
  </gazebo>
"""

# chassis front edge is x = 0.225; pitch 0.5 rad looks down at the platform
_BASE = dict(name='base_cam', parent='chassis_link', xyz='0.2 0 0.2', rpy='0 0.5 0',
             topic=BASE_TOPIC, fov=1.2, near=0.05)
# rpy 0 -pi/2 0 turns camera +x onto tool0 +z; 6 cm to the side and 5 cm along the approach axis
_WRIST = dict(name='wrist_cam', parent='tool0', xyz='0.06 0 0.05', rpy='0 -1.5708 0',
              topic=WRIST_TOPIC, fov=1.4, near=0.03)


def camera_topics(mode):
    """Image topics that `mode` adds."""
    _check(mode)
    return {'base': [BASE_TOPIC], 'wrist': [WRIST_TOPIC], 'both': [BASE_TOPIC, WRIST_TOPIC]}[mode]


def _check(mode):
    if mode not in MODES:
        raise ValueError(f'ROBOT_CAMERAS={mode!r} is not one of {MODES}')


def add_cameras(urdf, mode):
    """The URDF text with the cameras of `mode` added just before the closing robot tag."""
    _check(mode)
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
