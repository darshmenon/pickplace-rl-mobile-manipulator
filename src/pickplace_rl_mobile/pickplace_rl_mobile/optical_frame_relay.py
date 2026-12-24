#!/usr/bin/env python3
"""Republish the base RGB-D images with an optical frame id, for RTAB-Map.

Gazebo's rgbd_camera stamps its images with a link that looks along +x (see robot_cameras.py).
RTAB-Map expects the optical convention (z forward, x right, y down), so it would project depth
into the wrong axes. This node copies the three camera topics under a new prefix and replaces
the header frame id with the optical frame; the launch file publishes the static transform
from the camera link to that optical frame.

  python3 -m pickplace_rl_mobile.optical_frame_relay --camera base_cam
"""

import argparse

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

# (input topic, output topic, message type) for a camera called CAM
_TOPICS = (
    ('/{c}/color/image_raw', '/{c}_optical/color/image_raw', Image),
    ('/{c}/depth/image_rect_raw', '/{c}_optical/depth/image_rect_raw', Image),
    ('/{c}/depth/camera_info', '/{c}_optical/depth/camera_info', CameraInfo),
)


class OpticalFrameRelay(Node):
    """Copy camera messages with header.frame_id set to the optical frame."""

    def __init__(self, camera):
        super().__init__('optical_frame_relay')
        self._frame = f'{camera}_optical_frame'
        self._pubs = []
        for src, dst, msg_type in _TOPICS:
            pub = self.create_publisher(msg_type, dst.format(c=camera), 10)
            self.create_subscription(msg_type, src.format(c=camera), self._make_cb(pub), 10)
            self._pubs.append(pub)

    def _make_cb(self, pub):
        def cb(msg):
            msg.header.frame_id = self._frame
            pub.publish(msg)
        return cb


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', default='base_cam')
    args, ros_args = parser.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = OpticalFrameRelay(args.camera)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
