"""The reBot Arm B601-RS's simulated Intel RealSense D405 (wire/ros2_realsense.py and its plan in
wire/robots/rebot_b601_rs.py), without ROS: it publishes exactly the recorded streams (colour
rgb8 and depth aligned to colour, 16UC1 in mm with 0 outside the recorded range, both in the
colour optical frame; the depth stream in the depth optical frame; each with the recorded
CameraInfo and QoS; each image, camera info and metadata only while its own topic has a
subscriber), stamped with the sample's acquisition time; it declares the recorded parameters
with their values and descriptors, answers their sets as each descriptor's notes record, and
applies them as the driver does (streams switched on and off, the aligned topics, the
decimation, hole-filling and rotation filters and the colorizer); it answers its services and
action as the driver does for a D405; and its plan runs the camera beside the boot and no mount
transform (simulator spec §3 Robot authority, Sensor calibration, Real-robot fidelity)."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire")):
    if p not in sys.path:
        sys.path.insert(0, p)

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
RECT = "/camera/camera/depth/image_rect_raw"
INFOS = {COLOR: "/camera/camera/color/camera_info",
         DEPTH: "/camera/camera/aligned_depth_to_color/camera_info",
         RECT: "/camera/camera/depth/camera_info"}
METADATA = {"color": "/camera/camera/color/metadata", "depth": "/camera/camera/depth/metadata"}
EXTRINSICS = "/camera/camera/extrinsics/depth_to_color"
TYPES = ("not set", "bool", "integer", "double", "string", "byte_array", "bool_array",
         "integer_array", "double_array", "string_array")


class Msg:
    """A message with a header and whatever fields the code sets."""

    def __init__(self, **kw):
        self.header = types.SimpleNamespace(stamp=None, frame_id="")
        self.__dict__.update(kw)


class Image(Msg):
    pass


class Metadata(Msg):
    pass


class Extrinsics(Msg):
    pass


class CameraInfo(Msg):
    def __init__(self):
        super().__init__(width=0, height=0, distortion_model="", d=[], k=[0.0] * 9,
                         r=[0.0] * 9, p=[0.0] * 12)


class TFMessage:
    def __init__(self):
        self.transforms = []


class TransformStamped(Msg):
    def __init__(self):
        super().__init__(child_frame_id="", transform=types.SimpleNamespace(
            translation=types.SimpleNamespace(), rotation=types.SimpleNamespace()))


class Time:
    def __init__(self, sec=0, nanosec=0):
        self.sec, self.nanosec = sec, nanosec


class Result:
    def __init__(self, successful=True, reason=""):
        self.successful, self.reason = successful, reason


class Parameter:
    """rclpy's Parameter: a name, a value and its type."""

    def __init__(self, name, type_=None, value=None, kind=None):
        import ros2_realsense

        self.name, self.value = name, value
        self.type_ = types.SimpleNamespace(value=TYPES.index(kind or ros2_realsense.type_of(value)))


class Node:
    """An rclpy node's publishing and parameter surface."""

    def __init__(self, *args, **kw):
        self.sent = {}
        self.created = {}
        self.live = {}
        self.subscribers = {}
        self.params = {}
        self.descriptors = {}

    def create_publisher(self, typ, topic, qos):
        self.created[topic] = (typ, qos)
        node = self

        class Pub:
            def publish(self, msg):
                assert node.live.get(topic) is self, f"{topic}: published on a destroyed publisher"
                node.sent.setdefault(topic, []).append(msg)

            def get_subscription_count(self):
                return node.subscribers.get(topic, 0)
        pub = Pub()
        self.live[topic] = pub
        return pub

    def destroy_publisher(self, pub):
        self.live = {t: p for t, p in self.live.items() if p is not pub}

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=Time))

    def declare_parameter(self, name, value, descriptor=None):
        assert name not in self.params, name
        self.params[name] = value
        self.descriptors[name] = descriptor

    def set_parameters_atomically(self, parameters):
        for p in parameters:
            self.params[p.name] = p.value
        return Result(successful=True)


class Link:
    def __init__(self):
        self.subs, self.next = {}, 1
        self.lost = types.SimpleNamespace(is_set=lambda: False)

    def subscribe(self, stream, rate, callback, **params):
        sid, self.next = self.next, self.next + 1
        self.subs[sid] = (stream, rate, callback, params)
        return sid

    def unsubscribe(self, sid):
        self.subs.pop(sid)


@pytest.fixture
def d405(monkeypatch):
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    qos = lambda **kw: types.SimpleNamespace(**kw)  # noqa: E731
    enum = lambda *names: types.SimpleNamespace(**{n: n for n in names})  # noqa: E731
    msg = lambda **kw: types.SimpleNamespace(**kw)  # noqa: E731
    module("rclpy")
    module("rclpy.qos", QoSProfile=qos, HistoryPolicy=enum("KEEP_LAST"),
           ReliabilityPolicy=enum("RELIABLE", "BEST_EFFORT"),
           DurabilityPolicy=enum("VOLATILE", "TRANSIENT_LOCAL"))
    module("rclpy.node", Node=Node)
    module("rclpy.parameter", Parameter=Parameter)
    module("rcl_interfaces")
    module("rcl_interfaces.msg", ParameterDescriptor=msg, IntegerRange=msg,
           FloatingPointRange=msg, SetParametersResult=Result)
    module("sensor_msgs")
    module("sensor_msgs.msg", Image=Image, CameraInfo=CameraInfo)
    module("builtin_interfaces")
    module("builtin_interfaces.msg", Time=Time)
    module("geometry_msgs")
    module("geometry_msgs.msg", TransformStamped=TransformStamped)
    module("tf2_msgs")
    module("tf2_msgs.msg", TFMessage=TFMessage)
    module("realsense2_camera_msgs")
    module("realsense2_camera_msgs.msg", Metadata=Metadata, Extrinsics=Extrinsics)
    monkeypatch.setenv("RSIM_ROBOT", "rebot_b601_rs")

    import common
    import ros2_realsense

    node = Node()
    return node, ros2_realsense.RealSenseD405(node, common.interface()), common.interface()


def frame(depth_m, w=640, h=360, stamp=12.5, rgb=True):
    depth = np.full((h, w), depth_m, np.float32).tobytes()
    if not rgb:
        return {"width": w, "height": h, "stamp": stamp}, depth
    return {"width": w, "height": h, "stamp": stamp}, \
        np.full((h, w, 3), 128, np.uint8).tobytes() + depth


def frame_mm(mm, rgb=None, stamp=12.5):
    """A render whose depth reads `mm` (millimetres, 0 for none) and, given, colour `rgb`."""
    h, w = mm.shape
    depth = (mm / 1000.0).astype(np.float32).tobytes()
    head = {"width": w, "height": h, "stamp": stamp}
    return head, depth if rgb is None else rgb.astype(np.uint8).tobytes() + depth


def subscribe_all(node):
    node.subscribers = {t: 1 for t in (COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values())}


def camera_rows(iface):
    return [r for r in iface["parameters"] if r.get("node") == "/camera/camera"
            and not r.get("optional")]


def image(msg):
    channels = 3 if msg.encoding == "rgb8" else 1
    dtype = np.uint8 if msg.encoding == "rgb8" else np.uint16
    shape = (msg.height, msg.width, channels) if channels == 3 else (msg.height, msg.width)
    return np.frombuffer(bytes(msg.data), dtype).reshape(shape)


def test_publishes_the_recorded_streams_in_the_recorded_frame(d405):
    node, cam, iface = d405
    rows = {t["name"]: t for t in iface["topics"]}
    assert set(node.created) == {COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values(),
                                 EXTRINSICS, "/tf_static"}
    for topic, (_, qos) in node.created.items():
        want = rows[topic]["qos"]
        assert qos.reliability == want["reliability"].upper(), topic
        assert qos.durability == want["durability"].upper(), topic
        if "depth" in want:
            assert qos.depth == want["depth"], topic
    subscribe_all(node)
    cam.on_frame(*frame(0.3))
    cam.on_rect_frame(*frame(0.3, rgb=False))
    for topic, encoding, step in ((COLOR, "rgb8", 640 * 3), (DEPTH, "16UC1", 640 * 2),
                                  (RECT, "16UC1", 640 * 2)):
        img = node.sent[topic][-1]
        assert (img.height, img.width, img.encoding, img.step) == (360, 640, encoding, step)
        assert img.header.frame_id == rows[topic]["frame_id"]
        assert (img.header.stamp.sec, img.header.stamp.nanosec) == (12, 500_000_000)
        assert len(img.data) == step * 360
        info = node.sent[INFOS[topic]][-1]
        assert info.header.frame_id == rows[INFOS[topic]]["frame_id"] == img.header.frame_id
        assert (info.width, info.height) == (640, 360)
        assert (info.k[0], info.k[4], info.k[2], info.k[5]) == (337.2, 337.2, 319.5, 179.5)
        assert info.k[8] == 1.0 and info.r[0] == info.r[4] == info.r[8] == 1.0
        assert info.p[0] == 337.2 and info.p[5] == 337.2 and info.p[10] == 1.0
        assert info.header.stamp.sec == 12
    assert node.sent[COLOR][-1].header.frame_id == "camera_color_optical_frame"
    assert node.sent[RECT][-1].header.frame_id == "camera_depth_optical_frame"
    assert bytes(node.sent[COLOR][-1].data) == frame(0.3)[1][:640 * 360 * 3]
    # the extrinsics and the four static transforms, once, latched
    [ext] = node.sent[EXTRINSICS]
    assert ext.rotation == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] and ext.translation == [0.0] * 3
    [tf] = node.sent["/tf_static"]
    assert {(t.header.frame_id, t.child_frame_id) for t in tf.transforms} == \
        {(r["parent"], r["child"]) for r in iface["tf"]
         if r.get("publisher") == "/camera/camera" and not r.get("optional")}
    assert len(tf.transforms) == 4


def test_the_two_streams_render_their_own_model_cameras(d405):
    node, cam, iface = d405
    link = Link()
    cam.start(link)
    got = {params["camera"]: (rate, params["rgb"], params["depth"])
           for _, rate, _, params in link.subs.values()}
    assert got == {"camera_color_optical_frame": (30.0, True, True),
                   "camera_depth_optical_frame": (30.0, False, True)}


def test_depth_is_millimetres_and_zero_outside_the_recorded_range(d405):
    node, cam, iface = d405
    subscribe_all(node)
    for topic in (DEPTH, RECT):
        row = next(c for c in iface["sensors"]["cameras"] if c["image_topic"] == topic)
        assert row["range_basis"] == "manufacturer" and tuple(row["range_m"]) == (0.07, 0.5)
    assert cam.depth_range == cam.rect_range == (0.07, 0.5)
    for metres, want in ((0.3, 300), (0.07, 70), (0.5, 500), (0.05, 0), (0.6, 0),
                         (float("inf"), 0)):
        cam.on_frame(*frame(metres))
        cam.on_rect_frame(*frame(metres, rgb=False))
        for topic in (DEPTH, RECT):
            mm = np.frombuffer(bytes(node.sent[topic][-1].data), np.uint16)
            assert (mm == want).all(), (topic, metres)


def test_images_and_infos_go_out_only_while_their_own_topic_has_a_subscriber(d405):
    """ros2.yml: "Images and camera infos are published only while their topic has a
    subscriber (base_realsense_node.cpp L1272, L1327), as metadata are"."""
    node, cam, iface = d405
    rows = {t["name"]: t for t in iface["topics"]}
    for topic in (COLOR, DEPTH, RECT, *INFOS.values()):
        assert "only while the topic has a subscriber" in rows[topic]["rate_note"], topic
    sent_before = set(node.sent)          # the latched extrinsics and /tf_static
    for _ in range(3):
        cam.on_frame(*frame(0.3))
        cam.on_rect_frame(*frame(0.3, rgb=False))
    assert set(node.sent) == sent_before
    # one topic subscribed: only its messages, not its camera info's, nor the other streams'
    node.subscribers = {COLOR: 1}
    cam.on_frame(*frame(0.3))
    cam.on_rect_frame(*frame(0.3, rgb=False))
    assert set(node.sent) - sent_before == {COLOR} and len(node.sent[COLOR]) == 1
    node.subscribers = {INFOS[RECT]: 1}
    cam.on_rect_frame(*frame(0.3, rgb=False))
    assert set(node.sent) - sent_before == {COLOR, INFOS[RECT]}
    # every topic subscribed: one message per frame on each
    node.sent = {}
    subscribe_all(node)
    for _ in range(2):
        cam.on_frame(*frame(0.3, stamp=20.25))
        cam.on_rect_frame(*frame(0.3, stamp=20.25, rgb=False))
    assert {t: len(m) for t, m in node.sent.items()} == \
        {t: 2 for t in (COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values())}
    # metadata: one per frame of its stream, with the frame number the device counted all along
    for stream, frame_id, number in (("color", "camera_color_optical_frame", 6),
                                     ("depth", "camera_depth_optical_frame", 7)):
        msg = node.sent[METADATA[stream]][-1]
        assert msg.header.frame_id == frame_id
        assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (20, 250_000_000)
        md = json.loads(msg.json_data)
        assert list(md)[:3] == ["frame_number", "clock_domain", "frame_timestamp"]
        assert md["frame_number"] == number and md["clock_domain"] == "global_time"
        assert md["frame_timestamp"] == 20250.0 and '"frame_timestamp":20250.000000' in msg.json_data
        assert {"hw_timestamp", "time_of_arrival", "backend_timestamp", "raw_frame_size"} <= set(md)
        assert md["raw_frame_size"] == 640 * 360 * 2


def test_the_recorded_parameters_are_declared_with_their_values_and_descriptors(d405):
    import ros2_realsense

    node, _, iface = d405
    ros2_realsense.declare_parameters(node, iface)
    rows = camera_rows(iface)
    assert len(rows) == 141
    assert node.params == {r["name"]: r["value"] for r in rows}
    assert not any(n.startswith("qos_overrides.") for n in node.params)
    for r in rows:
        d, got = r["descriptor"], node.descriptors[r["name"]]
        assert (got.name, TYPES[got.type], got.read_only, got.dynamic_typing) == \
            (r["name"], d["type"], d["read_only"], d["dynamic_typing"]), r["name"]
        assert (got.description, got.additional_constraints) == \
            (d.get("description", ""), d.get("additional_constraints", "")), r["name"]
        for key in ("integer_range", "floating_point_range"):
            want = [d[key]] if key in d else []
            assert [vars(x) for x in getattr(got, key, [])] == want, (r["name"], key)
    dyn = [r for r in rows if r["descriptor"]["dynamic_typing"]]
    assert (len(dyn), sum("description" in r["descriptor"] for r in rows)) == (131, 94)
    assert node.descriptors["depth_module.exposure"].integer_range[0].to_value == 165000
    assert node.descriptors["depth_module.exposure"].description == \
        "Depth Exposure (usec)\nDefault value: 33000"


#: a value of each parameter type
SAMPLES = {"bool": True, "integer": 3, "double": 2.5, "string": "x", "byte_array": [b"\x01"],
           "bool_array": [True, False], "integer_array": [1, 2], "double_array": [1.5],
           "string_array": ["a"]}


def samples(d: dict) -> list:
    """(type, value, inside) of every type; a number of a ranged type at the range's start,
    which rclcpp always accepts."""
    start = {"integer": d.get("integer_range", {}).get("from_value"),
             "double": d.get("floating_point_range", {}).get("from_value")}
    return [(k, v if start.get(k) is None else start[k], True) for k, v in SAMPLES.items()]


def range_samples(d: dict) -> list:
    """(type, value, inside) at the ends of the recorded range, beyond them and off its step."""
    out = []
    r = d.get("integer_range")
    if r:
        lo, hi = r["from_value"], r["to_value"]
        out += [("integer", lo, True), ("integer", hi, True), ("integer", lo - 1, False),
                ("integer", hi + 1, False)]
    r = d.get("floating_point_range")
    if r:
        lo, hi, step = r["from_value"], r["to_value"], r["step"]
        beyond = max(step, 1.0)
        out += [("double", lo, True), ("double", hi, True), ("double", lo - beyond, False),
                ("double", hi + beyond, False), ("double", lo + step / 2, False),
                ("double", lo + step, True)]
    return out


def recorded_outcome(row: dict, kind: str, inside: bool) -> tuple:
    """What the row's descriptor notes record for a set of a value of type `kind` (inside or
    beyond the recorded range): (successful, reason)."""
    d = row["descriptor"]
    notes = d["notes"]
    if "ANY value of ANY type is accepted" in notes:
        return True, ""
    static = re.search(r'reason "(Wrong parameter type, parameter \{\S+\} is of type \{\w+\}, '
                       r'setting it to \{)<new type>(\} is not allowed\.)"', notes)
    if static:
        return (True, "") if kind == d["type"] else (False, static.group(1) + kind + static.group(2))
    rng = re.search(r'reason "(Parameter \{\S+\} doesn\'t comply with (?:integer|floating point) '
                    r'range\.)"', notes)
    if rng and not inside:
        return False, rng.group(1)
    typed = re.search(r'reason "(parameter \'\S+\' has invalid type: expected \[\w+\] got \[)'
                      r'<new type>(\])"', notes)
    if typed and kind != d["type"]:
        return False, typed.group(1) + kind + typed.group(2)
    return True, ""


def test_sets_are_answered_as_each_descriptor_records(d405):
    """Every served parameter, a value of every type, and values at, beyond and between the
    steps of its range: check_set answers what the row's notes record, with their reasons
    (rclcpp's range and static-type wording, the driver's type errors)."""
    import ros2_realsense

    _, _, iface = d405
    covered = 0
    for row in camera_rows(iface):
        notes = row["descriptor"]["notes"]
        assert re.search(r"ANY value of ANY type is accepted|Wrong parameter type, parameter \{|"
                         r"has invalid type: expected \[", notes), row["name"]
        cases = samples(row["descriptor"]) + range_samples(row["descriptor"])
        for kind, value, inside in cases:
            want = recorded_outcome(row, kind, inside)
            assert ros2_realsense.check_set(row, value) == want, (row["name"], kind, value)
            covered += 1
        if row["descriptor"]["dynamic_typing"]:
            # undeclaring (a value "not set"): the driver's typed parameters refuse it as a type
            ok, reason = ros2_realsense.check_set(row, None)
            assert ok == (row["name"] in ros2_realsense.NO_FUNCTION), row["name"]
        else:
            assert ros2_realsense.check_set(row, None) == \
                (False, "cannot undeclare a statically typed parameter")
    assert covered > 141 * len(SAMPLES)
    no_function = {r["name"] for r in camera_rows(iface)
                   if "ANY value of ANY type is accepted" in r["descriptor"]["notes"]}
    assert no_function == ros2_realsense.NO_FUNCTION
    # the record's own examples
    rows = {r["name"]: r for r in camera_rows(iface)}
    assert ros2_realsense.check_set(rows["depth_module.exposure"], 200000) == \
        (False, "Parameter {depth_module.exposure} doesn't comply with integer range.")
    assert ros2_realsense.check_set(rows["camera_name"], 7) == (True, "")
    assert ros2_realsense.check_set(rows["serial_no"], 7) == (False, (
        "Wrong parameter type, parameter {serial_no} is of type {string}, setting it to "
        "{integer} is not allowed."))
    assert ros2_realsense.check_set(rows["enable_color"], "yes") == \
        (False, "parameter 'enable_color' has invalid type: expected [bool] got [string]")
    assert ros2_realsense.check_set(rows["depth_module.white_balance"], 4600) == (False, (
        "parameter 'depth_module.white_balance' has invalid type: expected [double] got [integer]"))


def test_qos_profile_and_format_values_the_driver_does_not_take_are_set_back(d405):
    """The QoS, profile and format rows' notes: any string is accepted; one the driver does not
    take is set back to the current value (the last taken QoS, the stream's current WxHxFPS,
    format); a profile of any of the sensor's video profiles is taken whatever its stream."""
    import ros2_realsense

    _, _, iface = d405
    rows = camera_rows(iface)
    resets = ros2_realsense.Resets(rows)
    qos = [r for r in rows if "Set ROS param back to: <old>" in r["descriptor"]["notes"]]
    profiles = [r for r in rows if "re-sets the current WxHxFPS string" in r["descriptor"]["notes"]]
    formats = [r for r in rows if "the current format string is re-set" in r["descriptor"]["notes"]]
    assert (len(qos), len(profiles), len(formats)) == (11, 3, 5)
    assert all(ros2_realsense.check_set(r, "anything") == (True, "") for r in qos + profiles + formats)
    for r in qos:
        name, old = r["name"], r["value"]
        assert resets.after(name, "NOT_A_PROFILE") == old
        assert resets.after(name, "sensor_data") == old           # the names are case-sensitive
        assert resets.after(name, "SENSOR_DATA") is None
        assert resets.after(name, "bogus") == "SENSOR_DATA"
    every = {o for r in profiles for o in ros2_realsense.options_of(r)}
    for r in profiles:
        name, old = r["name"], r["value"]
        assert resets.after(name, "0,0,0") == old and resets.after(name, "64Ox360x30") == old
        assert resets.after(name, "641x360x30") == old
        elsewhere = sorted(every - set(ros2_realsense.options_of(r)))
        for value in elsewhere[:1] + [" 424 X 240 , 15 "]:
            assert resets.after(name, value) is None, (name, value)
        assert resets.after(name, "0x0x0") == "424x240x15"
    offered = {o for r in formats for o in ros2_realsense.options_of(r)}
    for r in formats:
        name, old = r["name"], r["value"]
        mine = ros2_realsense.options_of(r)
        other = sorted(offered - set(mine))[0]
        assert resets.after(name, other) == old and resets.after(name, "") == old
        assert resets.after(name, mine[0].lower()) is None
        assert resets.after(name, "nope") == mine[0]


def test_the_node_answers_and_applies_sets_as_the_driver(d405):
    """The camera node: a refused set changes nothing, with the driver's reason; an accepted
    one is stored and its function runs; a value the driver does not take is set back without
    running the function; in one atomic set, a refusal by the callback fails it all, the other
    functions having run."""
    import ros2_realsense

    _, _, iface = d405
    node = ros2_realsense.camera_node(iface)
    ros2_realsense.declare_parameters(node, iface)
    ran = []
    node.on_set = lambda name, value: ran.append((name, value))
    result = node.set_parameters_atomically([Parameter("depth_module.exposure", value=200000)])
    assert (result.successful, result.reason) == \
        (False, "Parameter {depth_module.exposure} doesn't comply with integer range.")
    assert node.params["depth_module.exposure"] == 8500 and ran == []
    assert node.set_parameters_atomically([Parameter("camera_name", value=5)]).successful
    assert node.params["camera_name"] == 5 and ran == [("camera_name", 5)]
    assert node.set_parameters_atomically([Parameter("color_qos", value="BOGUS")]).successful
    assert node.params["color_qos"] == "SYSTEM_DEFAULT" and ran[-1] == ("color_qos", "BOGUS")
    ran.clear()
    result = node.set_parameters_atomically([Parameter("decimation_filter.enable", value=True),
                                             Parameter("enable_color", value="no")])
    assert (result.successful, result.reason) == \
        (False, "parameter 'enable_color' has invalid type: expected [bool] got [string]")
    assert node.params["decimation_filter.enable"] is False
    assert ran == [("decimation_filter.enable", True)]


# ---------------------------------------------------------------------- what a set does

def test_enable_color_restarts_the_sensor_without_the_colour_stream(d405):
    """enable_color false: the colour render stops, the colour, aligned and extrinsics topics
    go and /tf_static keeps only the depth's transforms; true brings them back."""
    node, cam, iface = d405
    link = Link()
    cam.start(link)
    subscribe_all(node)
    cam.set_parameter("enable_color", False)
    assert [s[2].__name__ for s in link.subs.values()] == ["on_rect_frame"]
    assert set(node.live) == {RECT, INFOS[RECT], METADATA["depth"], "/tf_static"}
    tf = node.sent["/tf_static"][-1]
    assert {t.child_frame_id for t in tf.transforms} == {"camera_depth_frame",
                                                          "camera_depth_optical_frame"}
    node.sent = {}
    cam.on_rect_frame(*frame(0.3, rgb=False))
    # align_depth.enable with no colour frame to align to: the filtered depth, then the original
    assert len(node.sent[RECT]) == len(node.sent[METADATA["depth"]]) == 2
    assert not {COLOR, DEPTH} & set(node.sent)
    cam.set_parameter("enable_color", True)
    assert sorted(s[2].__name__ for s in link.subs.values()) == ["on_frame", "on_rect_frame"]
    assert set(node.live) == {COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values(),
                              EXTRINSICS, "/tf_static"}
    assert len(node.sent[EXTRINSICS]) == 1 and len(node.sent["/tf_static"][-1].transforms) == 4
    node.sent = {}
    cam.on_frame(*frame(0.3))
    cam.on_rect_frame(*frame(0.3, rgb=False))
    assert {t: len(m) for t, m in node.sent.items() if t != "/tf_static"} == \
        {t: 1 for t in (COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values())}


def test_enable_depth_stops_the_depth_stream_and_the_aligned_depth(d405):
    node, cam, iface = d405
    link = Link()
    cam.start(link)
    subscribe_all(node)
    cam.set_parameter("enable_depth", False)
    assert [s[2].__name__ for s in link.subs.values()] == ["on_frame"]
    # the aligned publishers stay, beside the colour stream, with nothing to publish
    assert set(node.live) == {COLOR, DEPTH, INFOS[COLOR], INFOS[DEPTH], METADATA["color"],
                              EXTRINSICS, "/tf_static"}
    node.sent = {}
    cam.on_frame(*frame(0.3))
    assert set(node.sent) == {COLOR, INFOS[COLOR], METADATA["color"]}


def test_align_depth_enable_creates_and_removes_the_aligned_topics(d405):
    node, cam, iface = d405
    link = Link()
    cam.start(link)
    subs = dict(link.subs)
    subscribe_all(node)
    cam.set_parameter("align_depth.enable", False)
    assert link.subs == subs                      # the sensor keeps streaming
    assert not {DEPTH, INFOS[DEPTH]} & set(node.live)
    node.sent = {}
    cam.on_frame(*frame(0.3))
    cam.on_rect_frame(*frame(0.3, rgb=False))
    assert set(node.sent) == {COLOR, INFOS[COLOR], RECT, INFOS[RECT], *METADATA.values()}
    assert len(node.sent[RECT]) == 1
    cam.set_parameter("align_depth.enable", True)
    assert {DEPTH, INFOS[DEPTH]} <= set(node.live)
    cam.on_frame(*frame(0.3))
    assert len(node.sent[DEPTH]) == 1


def decimate_loops(z: np.ndarray, n: int) -> np.ndarray:
    """decimation_filter::decimate_depth, loop by loop (decimation-filter.cpp L376-L500)."""
    h, w = z.shape
    rh, rw = h // n, w // n
    out = np.zeros(((rh + 3) // 4 * 4, (rw + 3) // 4 * 4), np.uint16)
    for j in range(rh):
        for i in range(rw):
            kernel = [int(v) for v in z[j * n:(j + 1) * n, i * n:(i + 1) * n].ravel() if v]
            if not kernel:
                continue
            if n in (2, 3):
                out[j, i] = sorted(kernel)[(len(kernel) - 1) // 2]
            else:
                out[j, i] = sum(kernel) // len(kernel)
    return out


@pytest.mark.parametrize("n", range(1, 9))
def test_decimation_is_librealsense_s(d405, n):
    import ros2_realsense

    rng = np.random.default_rng(n)
    z = rng.integers(70, 501, (37, 46)).astype(np.uint16)
    z[rng.random(z.shape) < 0.4] = 0
    assert (ros2_realsense.decimate(z, n) == decimate_loops(z, n)).all()
    prof = ros2_realsense.decimated(cam_profile(46, 37), n)
    assert (prof["width"], prof["height"]) == ros2_realsense.decimate(z, n).shape[::-1]
    assert prof["intrinsics"]["fx"] == pytest.approx(337.2 / n)
    assert prof["intrinsics"]["cx"] == pytest.approx(319.5 / n)


def cam_profile(w, h, fx=337.2, cx=319.5, cy=179.5):
    return {"width": w, "height": h, "frame_id": "f",
            "intrinsics": {"fx": fx, "fy": fx, "cx": cx, "cy": cy,
                           "distortion_model": "plumb_bob", "d": [0.0] * 5}}


def test_decimation_shapes_the_depth_topic_or_the_aligned_one(d405):
    """decimation_filter.enable: with align_depth.enable the decimated depth is aligned to the
    colour (the depth topic keeps the frame as it came); without it the depth topic carries the
    decimated frame and a camera info scaled to it."""
    import ros2_realsense

    node, cam, iface = d405
    subscribe_all(node)
    rng = np.random.default_rng(1)
    mm = rng.integers(70, 501, (360, 640)).astype(np.uint16)
    cam.set_parameter("decimation_filter.enable", True)
    cam.on_frame(*frame_mm(mm, rgb=np.zeros((360, 640, 3))))
    cam.on_rect_frame(*frame_mm(mm))
    small = decimate_loops(mm, 2)
    want = ros2_realsense.align_to(small, ros2_realsense.decimated(cam.rect, 2), cam.color)
    assert (image(node.sent[DEPTH][-1]) == want).all()
    assert (want[1:-1, 1:-1] != 0).all()
    assert node.sent[INFOS[DEPTH]][-1].width == 640
    assert (image(node.sent[RECT][-1]) == mm).all()
    cam.set_parameter("align_depth.enable", False)
    cam.on_rect_frame(*frame_mm(mm))
    assert (image(node.sent[RECT][-1]) == small).all()
    info = node.sent[INFOS[RECT]][-1]
    assert (info.width, info.height) == (320, 180)
    assert (info.k[0], info.k[2], info.k[4], info.k[5]) == (168.6, 159.75, 168.6, 89.75)
    cam.set_parameter("decimation_filter.filter_magnitude", 3)
    cam.on_rect_frame(*frame_mm(mm))
    assert (node.sent[INFOS[RECT]][-1].width, node.sent[RECT][-1].width) == (216, 216)
    cam.set_parameter("decimation_filter.stream_filter", 2)      # colour frames only
    cam.on_rect_frame(*frame_mm(mm))
    assert node.sent[RECT][-1].width == node.sent[INFOS[RECT]][-1].width == 640


def align_loops(z, src, dst, units=0.001):
    """align_images / align_z_to_other, pixel by pixel in float32 (align.cpp L50-L121)."""
    f = np.float32
    si, di = src["intrinsics"], dst["intrinsics"]
    out = np.zeros((dst["height"], dst["width"]), np.uint16)
    for y, x in zip(*np.nonzero(z)):
        depth = f(units) * f(z[y, x])
        corners = []
        for off in (-0.5, 0.5):
            px, py = f(x) + f(off), f(y) + f(off)
            u = (depth * ((px - f(si["cx"])) / f(si["fx"]))) / depth * f(di["fx"]) + f(di["cx"])
            v = (depth * ((py - f(si["cy"])) / f(si["fy"]))) / depth * f(di["fy"]) + f(di["cy"])
            corners.append((int(u + f(0.5)), int(v + f(0.5))))
        (x0, y0), (x1, y1) = corners
        if x0 < 0 or y0 < 0 or x1 >= dst["width"] or y1 >= dst["height"]:
            continue
        for oy in range(y0, y1 + 1):
            for ox in range(x0, x1 + 1):
                out[oy, ox] = min(out[oy, ox], z[y, x]) if out[oy, ox] else z[y, x]
    return out


@pytest.mark.parametrize("n", (2, 3, 4))
def test_align_is_librealsense_s(d405, n):
    import ros2_realsense

    rng = np.random.default_rng(n)
    dst = cam_profile(48, 36, fx=50.0, cx=23.5, cy=17.5)
    src = ros2_realsense.decimated(dst, n)
    z = rng.integers(70, 501, (src["height"], src["width"])).astype(np.uint16)
    z[rng.random(z.shape) < 0.3] = 0
    assert (ros2_realsense.align_to(z, src, dst) == align_loops(z, src, dst)).all()
    # a turned depth onto the colour it no longer matches
    z = rng.integers(70, 501, (36, 48)).astype(np.uint16)
    rot = ros2_realsense.rotated(dst, 180)
    assert (ros2_realsense.align_to(z, rot, dst) == align_loops(z, rot, dst)).all()


def fill_loops(z, mode):
    """holes_fill_left / farest / nearest, pixel by pixel (hole-filling-filter.h)."""
    out = z.astype(np.int64).copy()
    h, w = z.shape
    if mode == 0:
        for j in range(h):
            for i in range(1, w):
                if not out[j, i]:
                    out[j, i] = out[j, i - 1]
        return out.astype(np.uint16)
    for j in range(1, h - 1):
        for i in range(1, w):
            if out[j, i]:
                continue
            tmp = out[j - 1, i]
            for q in (out[j - 1, i - 1], out[j, i - 1], out[j + 1, i - 1], out[j + 1, i]):
                if mode == 1 and q > tmp or mode == 2 and q and q < tmp:
                    tmp = q
            out[j, i] = tmp
    return out.astype(np.uint16)


@pytest.mark.parametrize("mode", (0, 1, 2))
def test_hole_filling_is_librealsense_s(d405, mode):
    import ros2_realsense

    rng = np.random.default_rng(mode)
    for share in (0.2, 0.6, 0.9):
        z = rng.integers(70, 501, (23, 31)).astype(np.uint16)
        z[rng.random(z.shape) < share] = 0
        assert (ros2_realsense.fill_holes(z, mode) == fill_loops(z, mode)).all(), share


def test_hole_filling_fills_the_depth_topic(d405):
    node, cam, iface = d405
    subscribe_all(node)
    mm = np.full((360, 640), 300, np.uint16)
    mm[:, 100:200] = 0
    mm[:, 0] = 250
    cam.set_parameter("align_depth.enable", False)
    cam.set_parameter("hole_filling_filter.enable", True)
    cam.set_parameter("hole_filling_filter.holes_fill", 0)
    cam.on_rect_frame(*frame_mm(mm))
    filled = image(node.sent[RECT][-1])
    assert (filled[:, 0] == 250).all() and (filled[:, 1:] == 300).all()


def test_rotation_turns_the_colour_and_the_depth(d405):
    """rotation_filter.enable: the colour and the depth turn (90 clockwise), and their camera
    infos follow where the width changes; a 180 turn keeps the width, and the driver keeps
    the info."""
    node, cam, iface = d405
    subscribe_all(node)
    rgb = np.zeros((360, 640, 3))
    rgb[0, 0] = (255, 0, 0)
    mm = np.full((360, 640), 300, np.uint16)
    mm[0, 0] = 200
    cam.set_parameter("rotation_filter.enable", True)
    cam.set_parameter("rotation_filter.rotation", 180.0)
    cam.on_frame(*frame_mm(mm, rgb=rgb))
    col, info = image(node.sent[COLOR][-1]), node.sent[INFOS[COLOR]][-1]
    assert col.shape == (360, 640, 3) and tuple(col[-1, -1]) == (255, 0, 0)
    assert (info.width, info.k[2]) == (640, 319.5)
    assert image(node.sent[DEPTH][-1])[-1, -1] == 200
    cam.set_parameter("rotation_filter.rotation", 90.0)
    cam.on_frame(*frame_mm(mm, rgb=rgb))
    col, info = image(node.sent[COLOR][-1]), node.sent[INFOS[COLOR]][-1]
    assert col.shape == (640, 360, 3) and tuple(col[0, -1]) == (255, 0, 0)
    assert (info.width, info.height, info.k[2], info.k[5]) == (360, 640, 180.5, 319.5)
    aligned = image(node.sent[DEPTH][-1])
    assert aligned.shape == (640, 360) and aligned[0, -1] == 200
    assert node.sent[INFOS[DEPTH]][-1].width == 360


def test_the_colorizer_is_librealsense_s(d405):
    import ros2_realsense

    c = ros2_realsense.Colorizer()
    z = np.zeros((2, 4), np.uint16)
    z[0] = 100
    z[1, :2] = 200
    rgb = c.colorize(z)
    # histogram equalization: 4 of 6 pixels at 100 mm or nearer -> 2/3; 200 mm -> 1 (jet's end)
    jet = ros2_realsense.color_table(0)
    assert tuple(rgb[0, 0]) == tuple(jet[int(np.float32(4) / np.float32(6) * np.float32(4000))].astype(np.uint8))
    assert tuple(rgb[1, 0]) == (50, 0, 0) and tuple(rgb[1, 3]) == (0, 0, 0)
    assert tuple(jet[2000]) == (255, 255, 0) and tuple(jet[0]) == (0, 0, 255)
    c.set("visual_preset", 1)        # Fixed: 0 to 6 m, no equalization
    assert (c.equalize, c.map_index, float(c.min), float(c.max)) == (False, 0, 0.0, 6.0)
    assert tuple(c.colorize(np.full((1, 1), 3000, np.uint16))[0, 0]) == (255, 255, 0)
    c.set("visual_preset", 0)
    c.set("min_distance", 7.0)       # above the max: the max goes to 16, equalization off
    assert (c.equalize, float(c.min), float(c.max)) == (False, 7.0, 16.0)
    c.set("max_distance", 1.0)       # below the min: the min goes to 0
    assert (float(c.min), float(c.max)) == (0.0, 1.0)
    assert len(ros2_realsense.color_table(7)) == 7 and len(ros2_realsense.COLOR_MAPS[8]) == 50


def test_the_colorizer_colours_the_depth_topics(d405):
    node, cam, iface = d405
    subscribe_all(node)
    cam.set_parameter("colorizer.enable", True)
    cam.on_frame(*frame(0.3))
    cam.on_rect_frame(*frame(0.3, rgb=False))
    for topic in (DEPTH, RECT):
        img = node.sent[topic][-1]
        assert (img.encoding, img.step, img.width, img.height) == ("rgb8", 640 * 3, 640, 360)
        assert (image(img) == (50, 0, 0)).all()
    cam.set_parameter("colorizer.visual_preset", 2)       # Near: Classic, 0.3 to 1.5 m
    cam.on_rect_frame(*frame(0.3, rgb=False))
    assert tuple(image(node.sent[RECT][-1])[0, 0]) == (30, 77, 203)


def test_services_answer_as_the_driver_does_for_a_d405(d405, monkeypatch):
    import ros2_realsense

    node, cam, iface = d405
    res = cam.device_info(None, types.SimpleNamespace())
    assert (res.device_name, res.sensors) == ("intel_realsense_d405", "depth_module")
    assert res.serial_number == res.firmware_version == res.physical_port == ""
    for _ in range(2):   # read and write alike
        res = cam.calib_config(None, types.SimpleNamespace(calib_config=""))
        assert res.success is False
        assert res.error_message == \
            "Exception occurred: Calibration Config not applicable for this device"
    # hw_reset: the streams stop, and start again with new frame numbers after the recorded
    # re-enumeration estimate (6 s), not reconnect_timeout, which the driver does not use there
    link = Link()
    cam.start(link)
    cam.on_frame(*frame(0.3))
    slept = []

    class Thread:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(ros2_realsense.threading, "Thread", Thread)
    monkeypatch.setattr(ros2_realsense.time, "sleep", slept.append)
    stopped = []
    real_stop = cam.stop
    monkeypatch.setattr(cam, "stop", lambda: (stopped.append(len(link.subs)), real_stop()))
    iface["parameters"] = [dict(r, value=1.5) if r["name"] == "reconnect_timeout" else r
                           for r in iface["parameters"]]
    cam.hw_reset(None, types.SimpleNamespace())
    assert stopped == [2] and slept == [ros2_realsense.REENUMERATION_S] == [6.0]
    assert len(link.subs) == 2
    assert cam.frames == {"color": 0, "depth": 0}


def test_resets_before_the_device_is_back_restart_its_streams_once(d405, monkeypatch):
    """Two hw_resets within REENUMERATION_S: one restart, after the second, and the two
    streams once (not twice, at double rate); a later reset stops them all; a start of a
    camera already streaming adds nothing."""
    import ros2_realsense

    node, cam, iface = d405
    pending = []

    class Thread:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            pending.append(self.target)      # run below, as REENUMERATION_S later

    monkeypatch.setattr(ros2_realsense.threading, "Thread", Thread)
    monkeypatch.setattr(ros2_realsense.time, "sleep", lambda s: None)
    link = Link()
    cam.start(link)
    cam.start(link)
    assert len(link.subs) == 2
    cam.hw_reset(None, types.SimpleNamespace())
    cam.hw_reset(None, types.SimpleNamespace())
    assert link.subs == {} and len(pending) == 2
    for restart in pending:
        restart()
    assert len(link.subs) == 2 and sorted(s[2].__name__ for s in link.subs.values()) == \
        ["on_frame", "on_rect_frame"]
    cam.hw_reset(None, types.SimpleNamespace())
    assert link.subs == {}


def test_the_record_serves_every_camera_row_this_wire_serves():
    """Every served /camera/camera endpoint of the record is one the wire provides: the topics
    above, the four services and the triggered-calibration action; no mount transform."""
    import common
    import ros2_realsense
    import registry

    iface = common.interface(registry.get("rebot_b601_rs"))
    topics = {t["name"] for t in common.served(iface["topics"]) if "/camera/camera" in t["nodes"]}
    assert topics == {COLOR, DEPTH, RECT, *INFOS.values(), *METADATA.values(),
                      ros2_realsense.EXTRINSICS, "/tf_static"}
    assert {s["name"] for s in common.services_of(iface, "/camera/camera")} == \
        set(ros2_realsense.SERVICES.values())
    assert [a["name"] for a in common.served(iface["actions"]) if a["node"] == "/camera/camera"] \
        == [ros2_realsense.ACTION]
    frames = {r["child"] for r in common.served(iface["tf"]) if r["publisher"] == "/camera/camera"}
    assert frames and all(r["parent"].startswith("camera_") for r in common.served(iface["tf"])
                          if r["child"] in frames | {"camera_link"})


def test_camera_helpers_are_shared_by_the_ros1_drivers():
    from robots import _camera, _ros1_drivers

    for name in ("camera_row", "fill_camera_info", "encode"):
        assert getattr(_ros1_drivers, name) is getattr(_camera, name)
    assert _camera.depth_mm(np.array([[0.0, 0.1, 1.2]], np.float32), (0.07, 0.5)).tolist() == \
        [[0, 100, 0]]


def test_the_plan_runs_the_camera_beside_the_boot_and_no_mount_publisher(monkeypatch):
    monkeypatch.setenv("RSIM_ROBOT", "rebot_b601_rs")
    import common
    import registry
    from robots import rebot_b601_rs

    iface = common.interface()
    plan = rebot_b601_rs.plan(registry.get("rebot_b601_rs"), iface, {})
    procs = dict(plan.procs)
    assert set(procs) == {"bringup", "/camera/camera"}
    assert procs["/camera/camera"][-1].endswith("ros2_realsense.py")
    assert {n["name"] for n in common.served(iface["nodes"])} == \
        {"/reBotArmController", "/robot_state_publisher", "/camera/camera"}


def test_the_model_cameras_are_the_recorded_ones():
    import mujoco

    import registry

    r = registry.get("rebot_b601_rs")
    model = mujoco.MjModel.from_xml_path(str(r.folder_path / "model.xml"))
    for name in ("camera_color_optical_frame", "camera_depth_optical_frame"):
        cam = model.camera(name)
        assert [int(v) for v in model.cam_resolution[cam.id]] == [640, 360]
        # the recorded 337.2 px focal length over 360 rows
        assert np.degrees(2 * np.arctan(180 / 337.2)) == pytest.approx(model.cam_fovy[cam.id],
                                                                      abs=1e-6)
        assert model.body(int(model.cam_bodyid[cam.id])).name == "gripper_end"
