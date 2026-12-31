"""The SO-101's wrist camera, /usb_cam (ros2_usb_cam.py, without ROS): the image as the driver
encodes it and its CameraInfo, each only while its own topic has a subscriber; capture and
calibration services; and the answers to parameter sets."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import common
import wirecheck
from test_realsense_camera import CameraInfo, Image, Link, Node, Parameter, Time, d405  # noqa: F401

RGB = np.random.default_rng(1).integers(0, 255, (480, 640, 3), np.uint8)


@pytest.fixture
def cam(d405, monkeypatch):  # noqa: F811  (the fake ROS modules)
    import ros2_usb_cam

    iface = wirecheck.interface("so101")
    node = ros2_usb_cam.camera_node(iface)
    c = ros2_usb_cam.UsbCam(node, iface)
    link = Link()
    c.start(link)
    ((stream, rate, frame, params),) = link.subs.values()
    assert (stream, rate) == ("camera", 30.0)
    assert params == {"camera": "default_cam", "width": 640, "height": 480, "rgb": True}
    return types.SimpleNamespace(node=node, cam=c, iface=iface, frame=lambda stamp=12.5: frame(
        {"stamp": stamp, "width": 640, "height": 480}, RGB.tobytes()))


def test_frames_only_for_subscribers(cam):
    cam.frame()
    assert cam.node.sent == {}
    cam.node.subscribers = {"/image_raw": 1, "/camera_info": 1}
    cam.frame(12.5)
    (img,), (info,) = cam.node.sent["/image_raw"], cam.node.sent["/camera_info"]
    assert (img.encoding, img.step, img.width, img.height) == ("yuv422_yuy2", 1280, 640, 480)
    assert len(img.data) == 1280 * 480
    luma = RGB @ [0.299, 0.587, 0.114]
    assert np.abs(np.asarray(img.data).reshape(480, 1280)[:, 0::2] - luma).max() <= 1.0
    for msg in (img, info):
        assert msg.header.frame_id == "default_cam"
        assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (12, 500000000)
    assert (info.width, info.height) == (640, 480) and not any(info.k)      # uncalibrated


def test_capture_and_calibration(cam):
    cam.node.subscribers = {"/image_raw": 1, "/camera_info": 1}
    answer = lambda: types.SimpleNamespace(success=False, message="", status_message="")  # noqa: E731
    res = cam.cam.set_capture(types.SimpleNamespace(data=False), answer())
    assert (res.success, res.message) == (False, "Stop Capturing")
    cam.frame()
    assert cam.node.sent == {}
    sent = CameraInfo()
    sent.width, sent.height, sent.k = 640, 480, [600.0] * 9
    sent.header.frame_id = "elsewhere"
    assert cam.cam.set_camera_info(types.SimpleNamespace(camera_info=sent), answer()).success
    res = cam.cam.set_capture(types.SimpleNamespace(data=True), answer())
    assert (res.success, res.message) == (False, "Start Capturing")
    cam.frame()
    (info,) = cam.node.sent["/camera_info"]
    assert info.k == [600.0] * 9 and info.header.frame_id == "default_cam"


def test_parameters_are_the_recorded_ones_and_sets_are_answered_as_the_driver_does(cam):
    rows = {r["name"]: r["value"] for r in common.params_of(cam.iface, "/usb_cam")}
    assert cam.node.params == rows and len(rows) == 22
    ok = cam.node.set_parameters_atomically([Parameter("contrast", value=10)])
    assert (ok.successful, ok.reason) == (True, "success")
    bad = cam.node.set_parameters_atomically([Parameter("contrast", value="high")])
    assert not bad.successful and "Wrong parameter type" in bad.reason
    assert cam.node.params["contrast"] == 10
