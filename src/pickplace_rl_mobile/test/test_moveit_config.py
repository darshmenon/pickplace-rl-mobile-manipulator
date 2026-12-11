"""The MoveIt config files that kept move_group from starting or executing on this robot.

Each check is one failure seen when bringing move_group up on the mobile UR3 (Humble):
a chain solver for a joint-list group, an SRDF named for another robot, list-style OMPL
adapters, a controller named in controller_names with no definition, and an octomap
frame that does not follow the base.
"""
import os
import re
import xml.etree.ElementTree as ET

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CFG = os.path.join(ROOT, 'moveit_config', 'config')
URDF = os.path.join(ROOT, 'pickplace_rl_mobile', 'urdf', 'mobile_ur3.urdf')
CHAIN_GROUPS = {'arm'}


def _yaml(name):
    with open(os.path.join(CFG, name)) as f:
        return yaml.safe_load(f)


def _srdf():
    return ET.parse(os.path.join(CFG, 'mobile_ur3.srdf')).getroot()


def test_srdf_robot_name_matches_urdf():
    urdf_name = ET.parse(URDF).getroot().get('name')
    assert _srdf().get('name') == urdf_name


def test_kinematics_only_for_chain_groups():
    solvers = set(_yaml('kinematics.yaml'))
    chains = {g.get('name') for g in _srdf().findall('group') if g.find('chain') is not None}
    assert solvers <= chains, f'solver for a group that is not a chain: {solvers - chains}'
    assert CHAIN_GROUPS <= solvers


def test_every_listed_controller_is_defined():
    mgr = _yaml('moveit_controllers.yaml')['moveit_simple_controller_manager']
    for name in mgr['controller_names']:
        assert name in mgr, f'{name} is in controller_names but has no definition'


def test_planner_adapters_are_strings():
    """Humble reads request_adapters and response_adapters as one string, not a list."""
    for name in ('ompl_planning.yaml', 'pilz_industrial_motion_planner_planning.yaml',
                 'stomp_planning.yaml'):
        cfg = _yaml(name)
        for key in ('request_adapters', 'response_adapters'):
            if key in cfg:
                assert isinstance(cfg[key], str), f'{name}: {key} is a {type(cfg[key]).__name__}'


def test_each_pipeline_names_its_planner_plugin_as_a_string():
    """Humble reads planning_plugin (a string). The newer planning_plugins list is ignored, and
    move_group then falls back to CHOMP, which fails here."""
    expect = {'ompl_planning.yaml': 'ompl_interface/OMPLPlanner',
              'pilz_industrial_motion_planner_planning.yaml':
                  'pilz_industrial_motion_planner/CommandPlanner',
              'stomp_planning.yaml': 'stomp_moveit/StompPlanner'}
    for name, plugin in expect.items():
        cfg = _yaml(name)
        assert cfg.get('planning_plugin') == plugin, name
        assert 'planning_plugins' not in cfg, name


def test_neighbouring_gripper_and_arm_links_are_not_self_collisions():
    """Without these pairs MoveIt reports the arm's start state as in collision."""
    off = {frozenset((d.get('link1'), d.get('link2')))
           for d in _srdf().findall('disable_collisions')}
    for a, b in (('robotiq_arg2f_base_link', 'right_outer_knuckle'),
                 ('robotiq_arg2f_base_link', 'left_inner_knuckle'),
                 ('right_outer_finger', 'right_inner_finger'),
                 ('base_link_inertia', 'shoulder_link')):
        assert frozenset((a, b)) in off, f'{a} / {b} not disabled'


def test_base_is_a_planar_virtual_joint_in_odom():
    joints = _srdf().findall('virtual_joint')
    assert [(j.get('type'), j.get('parent_frame'), j.get('child_link')) for j in joints] == [
        ('planar', 'odom', 'dummy_root')]


def test_octomap_updater_reads_the_base_camera_cloud():
    cfg = _yaml('sensors_3d.yaml')
    assert cfg['sensors'], 'octomap updater is switched off'
    topic = cfg[cfg['sensors'][0]]['point_cloud_topic']
    assert re.fullmatch(r'/(base|wrist)_cam/depth/color/points', topic), topic
