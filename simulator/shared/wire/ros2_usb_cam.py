#!/usr/bin/env python3
"""usb_cam wrist camera (ROS 2): the node `/usb_cam` of `ros2 run usb_cam usb_cam_node_exe`
with its default settings (robots_specs/so101/ros2.yml, `camera_boot`).

Serves exactly the recorded, non-optional endpoints of that node:

* the image (the recorded encoding) and its CameraInfo, from the simulation's rendering of the
  model camera named after the image frame id, each while its own topic has a subscriber, with
  the sample's acquisition time;
* `set_camera_info` (camera_info_manager): the request's calibration is published from then on,
  its header the frame's, and answered with success once stored;
* `set_capture`: capture starts or stops. The driver answers with the message alone and never
  sets `success`, which so stays false (usb_cam_node.cpp service_capture);
* the recorded parameters with their recorded values and declared descriptors. A set is answered
  as the driver's rclcpp node answers it: rclcpp's own checks (`ros2_realsense.client_check`),
  then the driver's callback, which accepts everything (reason "success") and hands the values
  to the V4L2 device. The rendering models none of the device's controls, and the driver itself
  takes the size, format, rate and frame id at its start only, so an accepted set changes nothing
  served.

    ros2_usb_cam.py            (inside a wire container, started by the robot's wire plan)
"""

from __future__ import annotations

import array
import copy
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common  # noqa: E402
from robots._camera import encode, fill_camera_info  # noqa: E402
from ros2_realsense import PARAM_TYPES, _time, client_check, descriptor, qos_of  # noqa: E402

NODE = "/usb_cam"
SET_CAPTURE = "/set_capture"
SET_CAMERA_INFO = "/usb_cam/set_camera_info"


def camera_node(iface: dict):
    """The rclpy node /usb_cam, its recorded parameters declared."""
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.node import Node

    rows = {r["name"]: r for r in common.params_of(iface, NODE)}

    class CameraNode(Node):
        def set_parameters_atomically(self, parameter_list):
            mine = [p for p in parameter_list if p.name in rows]
            for p in mine:
                ok, reason = client_check(rows[p.name], p.value, PARAM_TYPES[p.type_.value])
                if not ok:
                    return SetParametersResult(successful=False, reason=reason)
            result = super().set_parameters_atomically(parameter_list)
            if mine and result.successful:
                result.reason = "success"
            return result

    node = CameraNode(NODE.strip("/"))
    for row in rows.values():
        node.declare_parameter(row["name"], row["value"], descriptor(row))
    return node


class UsbCam:
    def __init__(self, node, iface: dict):
        from sensor_msgs.msg import CameraInfo, Image

        self.cam = next(c for c in iface["sensors"]["cameras"]
                        if c.get("camera_boot") and not c.get("optional"))
        self.lock = threading.Lock()
        self.capturing = True
        self.info = fill_camera_info(CameraInfo(), self.cam)
        topic = lambda name: common.topic_row(iface, name)  # noqa: E731
        self.image_pub = node.create_publisher(Image, self.cam["image_topic"],
                                               qos_of(topic(self.cam["image_topic"])))
        self.info_pub = node.create_publisher(CameraInfo, self.cam["info_topic"],
                                              qos_of(topic(self.cam["info_topic"])))

    def start(self, link):
        c = self.cam
        link.subscribe("camera", float(c["rate"]), self.on_frame, camera=c["frame_id"],
                       width=int(c["width"]), height=int(c["height"]), rgb=True)

    def on_frame(self, hd, payload):
        with self.lock:
            if not self.capturing:
                return
            info = copy.copy(self.info)
        stamp = _time(hd["stamp"])
        if self.image_pub.get_subscription_count():
            from sensor_msgs.msg import Image

            rgb = np.frombuffer(payload, np.uint8).reshape(hd["height"], hd["width"], 3)
            data, step = encode(rgb, self.cam["encoding"])
            img = Image()
            img.header.stamp, img.header.frame_id = stamp, self.cam["frame_id"]
            img.height, img.width, img.encoding = hd["height"], hd["width"], self.cam["encoding"]
            img.is_bigendian, img.step = 0, step
            img.data = array.array("B", data)
            self.image_pub.publish(img)
        if self.info_pub.get_subscription_count():
            info.header = type(info.header)()
            info.header.stamp, info.header.frame_id = stamp, self.cam["frame_id"]
            self.info_pub.publish(info)

    def set_capture(self, req, res):
        with self.lock:
            self.capturing = bool(req.data)
        res.message = "Start Capturing" if req.data else "Stop Capturing"
        return res

    def set_camera_info(self, req, res):
        with self.lock:
            self.info = copy.deepcopy(req.camera_info)
        res.success, res.status_message = True, ""
        return res


def main() -> int:
    import rclpy
    from sensor_msgs.srv import SetCameraInfo
    from std_srvs.srv import SetBool

    iface = common.interface()
    rclpy.init()
    node = camera_node(iface)
    cam = UsbCam(node, iface)
    node.create_service(SetBool, SET_CAPTURE, cam.set_capture)
    node.create_service(SetCameraInfo, SET_CAMERA_INFO, cam.set_camera_info)
    link = common.SimLink()
    common.exit_when_lost(link)
    cam.start(link)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
