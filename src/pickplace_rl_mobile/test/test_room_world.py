"""The room world keeps the task models of the base world and adds walls with a doorway."""
import os
import xml.etree.ElementTree as ET

_W = os.path.join(os.path.dirname(__file__), '..', 'worlds')


def _models(name):
    root = ET.parse(os.path.join(_W, name)).getroot()
    return {m.get('name'): m for m in root.iter('model')}


def test_task_models_match_base_world():
    base, room = _models('pickplace_world.world'), _models('pickplace_world_room.world')
    for name in ('object_bin', 'target_zone', 'pickup_object', 'static_camera_model'):
        assert ET.tostring(base[name]) == ET.tostring(room[name]), name


def test_room_has_walls_and_a_doorway():
    room = _models('pickplace_world_room.world')
    assert {'wall_front', 'wall_left', 'wall_right', 'wall_back_a', 'wall_back_b'} <= set(room)
    # two back wall segments leave a gap of 0.8 m between them
    ya, yb = (float(room[n].find('pose').text.split()[1]) for n in ('wall_back_a', 'wall_back_b'))
    width = ya - yb - 1.65
    assert abs(width - 0.8) < 1e-6


def test_carry_counts_as_back_where_the_base_parks_to_place():
    from pickplace_rl_mobile.room_task import CarryRoute
    route = CarryRoute([(-2.05, 0.0), (0.6, 0.18)])
    for xy in ((0.16, 0.0), (-2.0, 0.0), (0.16, 0.18)):
        route.update(xy)
    assert route.went_out and route.came_back
