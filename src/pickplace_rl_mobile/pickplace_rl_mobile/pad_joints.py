"""Opt-in Gazebo gripper variant with the finger pad joints fixed instead of mimic joints.

In Gazebo the two pad (inner finger) joints are soft mimic joints: they gave way by up to 22
degrees under load and stayed bent while a cube stuck on the open gripper. A fixed joint cannot
give way, but it also cannot follow the linkage: the pads are parallel only at one finger angle and
tilted by (finger angle - GRASP_ANGLE) elsewhere. GRASP_ANGLE is where parallel pads touch the
6.5 cm cube.
"""

import math
import re

# finger_joint angle where parallel pads have their inner faces 6.5 cm apart (from the URDF)
GRASP_ANGLE = 0.2245
PAD_JOINTS = ('left_inner_finger_joint', 'right_inner_finger_joint')


def fix_pad_joints(urdf, angle=GRASP_ANGLE):
    """The URDF text with both pad joints fixed, pads parallel at finger angle `angle`."""
    if not 0.0 <= angle <= 0.8 or not math.isfinite(angle):
        raise ValueError(f'pad angle {angle} is outside the finger range 0 to 0.8 rad')
    for name in PAD_JOINTS:
        found = re.search(rf'<joint name="{name}" type="revolute">.*?</joint>', urdf, re.DOTALL)
        if found is None:
            raise ValueError(f'no revolute joint {name} in the URDF')
        joint = found.group(0).replace('type="revolute"', 'type="fixed"')
        joint = re.sub(r'\s*<(mimic|limit|axis)\b[^>]*/>', '', joint)
        joint, n = re.subn(r'<origin rpy="[^"]*"', f'<origin rpy="{-angle:.4f} 0 0"', joint)
        if n != 1:
            raise ValueError(f'joint {name} has no single origin')
        # keep the finger link in the SDF: lumping it away would drop the pad friction again
        keep = (f'\n  <gazebo reference="{name}">\n'
                '    <preserveFixedJoint>true</preserveFixedJoint>\n'
                '    <disableFixedJointLumping>true</disableFixedJointLumping>\n'
                '  </gazebo>')
        urdf = urdf[:found.start()] + joint + keep + urdf[found.end():]
    return urdf
