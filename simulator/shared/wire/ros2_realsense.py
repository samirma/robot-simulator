#!/usr/bin/env python3
"""Intel RealSense D405 wrist camera (ROS 2): the node `/camera/camera` of realsense-ros'
`ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
depth_module.depth_profile:=640x360x30 depth_module.color_profile:=640x360x30`
(robots_specs/rebot_b601_rs/ros2.yml, `camera_boot`).

Serves exactly the recorded, non-optional endpoints of that node:

* the colour image (rgb8) and its CameraInfo and the depth aligned to colour (16UC1,
  millimetres, 0 where the sensor reports no depth, i.e. outside the recorded working range)
  and its CameraInfo, in the colour optical frame, from the rendered model camera named
  after the colour optical frame (colour and depth of one render, aligned by construction);
* the depth stream `depth/image_rect_raw` and its CameraInfo in the depth optical frame, from
  the rendered model camera named after that frame;
* each image and each CameraInfo only while its own topic has a subscriber, the frame not
  converted without one (base_realsense_node.cpp L1272, L1327);
* each stream's `metadata` (realsense2_camera_msgs/Metadata), one message per frame of its
  stream, built only while the topic has a subscriber, as the driver's publishMetadata does
  (base_realsense_node.cpp L1401-L1440): the JSON of the frame number, the clock domain
  (`global_time`, global_time_enabled), the frame timestamp (ms, six decimals) and the frame's
  metadata fields -- the hardware timestamp (`hw_timestamp`, us of the device clock since the
  node started) and the ones librealsense attaches to every UVC frame (`time_of_arrival` and
  `backend_timestamp`, ms of the host clock, and `raw_frame_size`, the frame's bytes at two per
  pixel). The record names no further field: which metadata a unit reports depends on its
  firmware and the host's kernel, so these are the simulator's choice, not D405 data;
* `extrinsics/depth_to_color`, once and latched: the recorded identity;
* the driver's static camera transforms (every recorded `tf` row this node publishes) on
  /tf_static, once and latched (transient local, as tf2_ros' StaticBroadcasterQoS);
* the recorded parameters with their recorded values and declared descriptors (type, read
  only, dynamic typing, description, range). A set is answered as the driver's rclcpp node
  answers it (`check_set`, the descriptors' notes): rclcpp's read-only, static-type and range
  checks with rclcpp's reasons, then the driver's callback, whose typed parameters refuse a
  value of another type ("parameter '<name>' has invalid type: ..."), while the parameters it
  declares without a function take any value of any type. A QoS, profile or format value the
  driver does not take is accepted and set back (`Resets`). What an accepted set does, as the
  driver (rs_node_setup.cpp updateSensors, base_realsense_node.cpp frame_callback) and
  librealsense do: enable_color and enable_depth restart the sensor with the wanted streams
  (the streams' publishers, extrinsics and static transforms re-created for the enabled ones
  only); align_depth.enable re-creates the publishers, the aligned topics only while it is on;
  the decimation, hole-filling and rotation filters and the colorizer run on the next frames
  (`decimate`, `fill_holes`, `rotate`, `Colorizer`; a depth no longer of the colour's geometry
  is aligned to it by `align_to`). Every other accepted set changes nothing the simulation
  serves: the device's options (exposure, gain, ...), which the render does not model, the
  profiles, formats, QoS and transport plugins a restarted stream would take, and the streams
  and filters that exist only as optional rows or are not simulated;
* the services `hw_reset` (the streams stop and, the device re-enumerated, start again with
  their frame numbers from 1, `REENUMERATION_S` after the last reset: the record's estimate of
  the D405's re-enumeration; the driver's reconnect_timeout plays no part, and the node keeps its
  endpoints meanwhile, a recorded adaptation), `device_info` (the
  device's name, `intel_realsense_d405`, and its sensor, `depth_module`, the names the driver
  derives from librealsense's "Intel RealSense D405" and "Stereo Module"; serial number,
  firmware, USB type, update id and port answer empty, as the driver does for an info the
  device does not report: no unit's values are recorded), `calib_config_read` and
  `calib_config_write` (success false with the exception librealsense's D400 calibration
  raises, "Calibration Config not applicable for this device",
  d400-auto-calibration.cpp L2195-L2203, as the driver reports it, rs_node_setup.cpp
  L657-L685);
* the action `triggered_calibration`: every goal accepted and every cancel accepted, as the
  driver does (actions.cpp L42-L58); the on-chip calibration it runs is the device firmware's
  and is not simulated, so every goal aborts with success false, calibration "{}" and that
  reason in error_msg, the driver's abort path (actions.cpp L138-L146).

Stamps are the samples' acquisition times.

    ros2_realsense.py            (inside a wire container, started by robots/rebot_b601_rs.py)
"""

from __future__ import annotations

import functools
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common  # noqa: E402
from robots._camera import camera_row, depth_mm, encode, fill_camera_info  # noqa: E402

NODE = "/camera/camera"
COLOR_IMAGE = "/camera/camera/color/image_raw"
DEPTH_IMAGE = "/camera/camera/aligned_depth_to_color/image_raw"
RECT_IMAGE = "/camera/camera/depth/image_rect_raw"
METADATA = {"color": "/camera/camera/color/metadata", "depth": "/camera/camera/depth/metadata"}
EXTRINSICS = "/camera/camera/extrinsics/depth_to_color"
SERVICES = {"hw_reset": "/camera/camera/hw_reset", "device_info": "/camera/camera/device_info",
            "calib_config_read": "/camera/camera/calib_config_read",
            "calib_config_write": "/camera/camera/calib_config_write"}
ACTION = "/camera/camera/triggered_calibration"
#: what DeviceInfo answers: the driver's create_graph_resource_name of librealsense's device
#: name, and of its one sensor ("Stereo Module", which rs2_to_ros calls "Depth Module")
DEVICE_NAME = "intel_realsense_d405"
SENSORS = "depth_module"
#: librealsense's D400 auto-calibration for get/set_calibration_config
CALIB_CONFIG_ERROR = "Calibration Config not applicable for this device"
CALIBRATION_ABORT = "on-chip calibration is not simulated"
#: s from a hw_reset to the re-enumerated device's streams: an estimate, no source gives it
#: (robots_specs/rebot_b601_rs/import.md, Wrist camera)
REENUMERATION_S = 6.0

#: rcl_interfaces/ParameterType ids, each named as rclcpp's to_string names it (the wording of
#: rclcpp's and the driver's refusals) and as the record's descriptors name a `type`
PARAM_TYPES = ("not set", "bool", "integer", "double", "string", "byte_array", "bool_array",
               "integer_array", "double_array", "string_array")
#: the parameters the driver declares with setParam and no function (parameters.cpp L27-L91):
#: any value of any type is accepted, logged as not changeable at runtime, and ignored
NO_FUNCTION = frozenset({"camera_name", "publish_tf", "diagnostics_period", "json_file_path",
                         "clip_distance", "occupancy_max_range", "linear_accel_cov",
                         "angular_velocity_cov", "hold_back_imu_for_frames", "base_frame_id",
                         "tf_prefix"})
#: librealsense's rs2_stream and rs2_format ids of the D405's depth stream, which a processing
#: block's stream_filter / stream_format_filter options select (0: any)
DEPTH_STREAM, Z16 = 1, 1
#: the profile parameters' value: width x height x fps (profile_manager.cpp L453)
PROFILE = re.compile(r"\s*([0-9]+)\s*[xX,]\s*([0-9]+)\s*[xX,]\s*([0-9]+)\s*")


def _time(stamp: float):
    from builtin_interfaces.msg import Time

    sec = int(stamp)
    return Time(sec=sec, nanosec=int(round((stamp - sec) * 1e9)) % 1_000_000_000)


def qos_of(row: dict, default_depth: int = 5):
    """The QoS profile a topic row records (reliability, durability, depth)."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    q = row.get("qos") or {}
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=int(q.get("depth", default_depth)),
                      reliability=ReliabilityPolicy.BEST_EFFORT
                      if q.get("reliability") == "best_effort" else ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL
                      if q.get("durability") == "transient_local" else DurabilityPolicy.VOLATILE)


def metadata_json(frame_number: int, stamp: float, hw_us: int, arrival: float, size: int) -> str:
    """A frame's metadata JSON as publishMetadata writes it: the fixed fields, then the frame's
    metadata in librealsense's enum order (frame timestamp as hw_timestamp)."""
    return ("{" + f'"frame_number":{frame_number},"clock_domain":"global_time",'
            f'"frame_timestamp":{stamp * 1000.0:.6f},"hw_timestamp":{hw_us},'
            f'"time_of_arrival":{int(arrival * 1000)},"backend_timestamp":{int(arrival * 1000)},'
            f'"raw_frame_size":{size}' + "}")


# ---------------------------------------------------------------------- parameter sets

def type_of(value) -> str:
    """The ROS parameter type of a Python value, as rclpy's Parameter.Type.from_parameter_value
    infers it."""
    if value is None:
        return "not set"
    for typ, name in ((bool, "bool"), (int, "integer"), (float, "double"), (str, "string")):
        if isinstance(value, typ):
            return name
    if isinstance(value, (list, tuple)):
        for typ, name in ((bytes, "byte_array"), (bool, "bool_array"), (int, "integer_array"),
                          (float, "double_array"), (str, "string_array")):
            if all(isinstance(v, typ) for v in value):
                return name
    raise TypeError(f"not a parameter value: {value!r}")


def _doubles_equal(x: float, y: float, ulp: float = 100.0) -> bool:
    """rclcpp's __are_doubles_equal."""
    return abs(x - y) <= sys.float_info.epsilon * abs(x + y) * ulp


def _cpp_round(x: float) -> float:
    """std::round: half away from zero."""
    return math.copysign(math.floor(abs(x) + 0.5), x) if math.isfinite(x) else x


def _in_range(d: dict, kind: str, value) -> bool:
    """rclcpp's __check_parameter_value_in_range: the declared range applies to a value of its
    own type only; both ends are always accepted; a step counts from from_value."""
    r = d.get("integer_range")
    if r and kind == "integer":
        lo, hi, step = int(r["from_value"]), int(r["to_value"]), int(r["step"])
        if value in (lo, hi):
            return True
        return lo <= value <= hi and (step == 0 or (value - lo) % step == 0)
    r = d.get("floating_point_range")
    if r and kind == "double":
        lo, hi, step = float(r["from_value"]), float(r["to_value"]), float(r["step"])
        if _doubles_equal(value, lo) or _doubles_equal(value, hi):
            return True
        if not lo <= value <= hi:
            return False
        return step == 0.0 or _doubles_equal(value, lo + _cpp_round((value - lo) / step) * step)
    return True


def client_check(row: dict, value, kind: str) -> tuple:
    """(successful, reason) of rclcpp's checks of a set of the recorded parameter `row` to
    `value` of ROS type `kind`, before any callback (node_parameters.cpp): read only, a statically
    typed parameter undeclared or set to another type, the declared range."""
    name, d = row["name"], row["descriptor"]
    if d.get("read_only"):
        return False, f"parameter '{name}' cannot be set because it is read-only"
    if kind == "not set" and not d["dynamic_typing"]:
        return False, "cannot undeclare a statically typed parameter"
    if not d["dynamic_typing"] and kind != d["type"]:
        return False, (f"Wrong parameter type, parameter {{{name}}} is of type {{{d['type']}}}, "
                       f"setting it to {{{kind}}} is not allowed.")
    if not _in_range(d, kind, value):
        what = "integer" if kind == "integer" else "floating point"
        return False, f"Parameter {{{name}}} doesn't comply with {what} range."
    return True, ""


def callback_check(row: dict, kind: str) -> tuple:
    """(successful, reason) of the driver's set-parameters callback for a value of ROS type
    `kind` (dynamic_params.cpp L25-L57): a parameter declared with a function reads the value
    as its declared type (get_value<T>, rclcpp's InvalidParameterTypeException); one declared
    without a function, and a statically typed one, which the callback does not know, take it."""
    name, d = row["name"], row["descriptor"]
    if not d["dynamic_typing"] or name in NO_FUNCTION or kind == d["type"]:
        return True, ""
    return False, f"parameter '{name}' has invalid type: expected [{d['type']}] got [{kind}]"


def check_set(row: dict, value, kind: str = None) -> tuple:
    """(successful, reason) the camera's node answers to a set of the recorded parameter `row`
    to `value` (of ROS type `kind`, by default the Python value's): rclcpp's checks of the
    declared descriptor, then the driver's own callback."""
    kind = kind or type_of(value)
    ok, reason = client_check(row, value, kind)
    return callback_check(row, kind) if ok else (ok, reason)


def options_of(row: dict) -> list:
    """The option list a recorded description gives ("Available options are:\\n...")."""
    return (row["descriptor"].get("description") or "").split("\n")[1:]


class Resets:
    """The value the driver's update thread sets a parameter back to, the parameter's function
    skipped, after an accepted set it does not take (profile_manager.cpp registerSensorQOSParam,
    registerProfileParameters): a QoS that is none of the listed profiles goes back to the last
    one taken; a profile (width x height x fps) of no video profile of the sensor, or with a 0,
    to the stream type's current one; a format the stream does not offer to its current one.
    Every value it takes becomes the current one; nothing else is set back."""

    def __init__(self, rows):
        rows = list(rows)
        self.qos = {r["name"]: r["value"] for r in rows if r["name"].endswith("_qos")}
        self.qos_options = {r["name"]: options_of(r) for r in rows if r["name"] in self.qos}
        self.profiles = {r["name"]: tuple(int(x) for x in PROFILE.fullmatch(r["value"]).groups())
                         for r in rows if r["name"].endswith("_profile")}
        #: every video profile of the sensor: the union of the profile parameters' lists
        self.sensor_profiles = {tuple(int(x) for x in PROFILE.fullmatch(o).groups())
                                for r in rows if r["name"] in self.profiles for o in options_of(r)}
        self.formats = {r["name"]: r["value"] for r in rows if r["name"].endswith("_format")}
        self.format_options = {r["name"]: options_of(r) for r in rows if r["name"] in self.formats}

    def after(self, name: str, value):
        """The value set back after an accepted set of `name` to `value`, or None."""
        if name in self.qos:
            if value in self.qos_options[name]:
                self.qos[name] = value
                return None
            return self.qos[name]
        if name in self.profiles:
            m = PROFILE.fullmatch(value)
            wanted = tuple(int(x) for x in m.groups()) if m else None
            if wanted and min(wanted) > 0 and wanted in self.sensor_profiles:
                self.profiles[name] = wanted
                return None
            return "x".join(str(x) for x in self.profiles[name])
        if name in self.formats:
            if value.upper() in self.format_options[name]:
                self.formats[name] = value.upper()
                return None
            return self.formats[name]
        return None


def descriptor(row: dict):
    """The rcl_interfaces ParameterDescriptor a recorded parameter row declares."""
    from rcl_interfaces.msg import FloatingPointRange, IntegerRange, ParameterDescriptor

    d = row["descriptor"]
    out = ParameterDescriptor(name=row["name"], type=PARAM_TYPES.index(d["type"]),
                              description=d.get("description", ""),
                              additional_constraints=d.get("additional_constraints", ""),
                              read_only=bool(d["read_only"]),
                              dynamic_typing=bool(d["dynamic_typing"]))
    if "integer_range" in d:
        r = d["integer_range"]
        out.integer_range = [IntegerRange(from_value=int(r["from_value"]),
                                          to_value=int(r["to_value"]), step=int(r["step"]))]
    if "floating_point_range" in d:
        r = d["floating_point_range"]
        out.floating_point_range = [FloatingPointRange(from_value=float(r["from_value"]),
                                                       to_value=float(r["to_value"]),
                                                       step=float(r["step"]))]
    return out


def declare_parameters(node, iface: dict) -> None:
    """The recorded parameters of the node with their recorded values and descriptors."""
    for row in common.params_of(iface, NODE):
        node.declare_parameter(row["name"], row["value"], descriptor(row))


def camera_node(iface: dict):
    """The rclpy node /camera/camera. A set of a recorded parameter (rclpy's parameter services
    set through set_parameters_atomically) is answered as the driver's node answers it: rclcpp's
    checks first, failing on the first refused parameter; then the driver's callback runs every
    parameter's function, a refused one failing the set with the last reason; only then does
    rclpy store the values. Each function's effect follows (`on_set`, the camera's), and a value
    the driver does not take is set back (`Resets`)."""
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    rows = {r["name"]: r for r in common.params_of(iface, NODE)}
    resets = Resets(rows.values())

    class CameraNode(Node):
        on_set = staticmethod(lambda name, value: None)

        def set_parameters_atomically(self, parameter_list):
            mine = [(p, rows[p.name], PARAM_TYPES[p.type_.value]) for p in parameter_list
                    if p.name in rows]
            for p, row, kind in mine:
                ok, reason = client_check(row, p.value, kind)
                if not ok:
                    return SetParametersResult(successful=False, reason=reason)
            ran, refused = [], None
            for p, row, kind in mine:
                ok, reason = callback_check(row, kind)
                if ok:
                    ran.append(p)
                else:
                    refused = reason
            result = SetParametersResult(successful=False, reason=refused) if refused \
                else super().set_parameters_atomically(parameter_list)
            if refused or result.successful:
                for p in ran:
                    back = resets.after(p.name, p.value)
                    self.on_set(p.name, p.value)
                    if back is not None:
                        super().set_parameters_atomically([Parameter(p.name, value=back)])
            return result

    return CameraNode("camera", namespace="camera")


# ---------------------------------------------------------------------- frame processing

def _intrinsics(prof: dict) -> tuple:
    i = prof["intrinsics"]
    return float(i["fx"]), float(i["fy"]), float(i["cx"]), float(i["cy"])


def _profile(prof: dict, width: int, height: int, fx, fy, cx, cy) -> dict:
    """A camera row with another geometry: what a processing block's output profile carries."""
    return dict(prof, width=int(width), height=int(height),
                intrinsics=dict(prof["intrinsics"], fx=fx, fy=fy, cx=cx, cy=cy))


def same_geometry(a: dict, b: dict) -> bool:
    return (a["width"], a["height"], _intrinsics(a)) == (b["width"], b["height"], _intrinsics(b))


def decimated(prof: dict, n: int) -> dict:
    """decimation_filter::update_output_profile: width and height divided by n and padded up to
    a multiple of 4, focal lengths and principal point divided by n."""
    fx, fy, cx, cy = _intrinsics(prof)
    pad = lambda x: (x // n + 3) // 4 * 4  # noqa: E731
    return _profile(prof, pad(int(prof["width"])), pad(int(prof["height"])),
                    fx / n, fy / n, cx / n, cy / n)


def decimate(z: np.ndarray, n: int) -> np.ndarray:
    """decimation_filter::decimate_depth (librealsense decimation-filter.cpp L376-L505): each
    n x n patch of a Z16 frame, its zero pixels left out, gives its median for n 2 and 3 (an
    even count's member one below the middle) and its mean (integer division) otherwise, 0 when
    every pixel is 0; the rows and columns the patches do not cover are dropped and the output
    is padded with zeros to the profile's size."""
    h, w = z.shape
    rh, rw = h // n, w // n
    blocks = z[:rh * n, :rw * n].reshape(rh, n, rw, n).transpose(0, 2, 1, 3).reshape(rh, rw, n * n)
    count = np.count_nonzero(blocks, axis=2)
    if n in (2, 3):
        ranked = np.sort(np.where(blocks != 0, blocks.astype(np.int32), 1 << 16), axis=2)
        val = np.take_along_axis(ranked, (np.maximum(count, 1) - 1)[..., None] // 2, axis=2)[..., 0]
    else:
        val = blocks.astype(np.int64).sum(axis=2) // np.maximum(count, 1)
    out = np.zeros(((rh + 3) // 4 * 4, (rw + 3) // 4 * 4), np.uint16)
    out[:rh, :rw] = np.where(count > 0, val, 0)
    return out


def fill_holes(z: np.ndarray, mode: int) -> np.ndarray:
    """hole_filling_filter (librealsense hole-filling-filter.h), in place on a copy, row by row
    left to right: 0 fills an empty pixel from its left neighbour (as filled; column 0 is never
    filled); 1 with the farthest of its up, up-left, left, down-left and down neighbours, 2 with
    the nearest non-empty one, starting from the up neighbour, so 0 where that is empty (first
    and last rows and column 0 never filled)."""
    out = z.copy()
    h, w = z.shape
    cols = np.arange(w)
    if mode == 0:
        src = np.maximum.accumulate(np.where(z != 0, cols, 0), axis=1)
        return np.take_along_axis(out, src, axis=1)
    big = np.int64(1 << 17)
    for j in range(1, h - 1):
        row, up, down = z[j].astype(np.int64), out[j - 1].astype(np.int64), z[j + 1].astype(np.int64)
        empty = row == 0
        empty[0] = False
        diag = np.r_[0, up[:-1]], np.r_[0, down[:-1]]
        if mode == 1:
            # v[i] = max(up, up-left, v[i-1], down-left, down): a running max that restarts at
            # every pixel that keeps its own value
            key = np.where(empty, np.maximum.reduce([up, diag[0], diag[1], down]), row)
            seg = np.cumsum(~empty) * big
            out[j] = np.maximum.accumulate(key + seg) - seg
        else:
            # v[i] = min of the non-empty among up, up-left, v[i-1], down-left, down, or 0 where up
            # is empty: a running min that restarts at a pixel keeping its value or left at 0
            inf = 1 << 16
            nz = lambda a: np.where(a != 0, a, inf)  # noqa: E731
            start = ~empty | (up == 0)
            key = np.where(empty, np.minimum.reduce([up, nz(diag[0]), nz(diag[1]), nz(down)]), nz(row))
            key = np.where(empty & (up == 0), inf, key)
            seg = np.cumsum(start) * big
            v = np.minimum.accumulate(key - seg) + seg
            out[j] = np.where(v >= inf, 0, v)
    return out


def rotated(prof: dict, angle: int) -> dict:
    """rotation_filter::update_output_profile (librealsense rotation-filter.cpp)."""
    fx, fy, cx, cy = _intrinsics(prof)
    w, h = int(prof["width"]), int(prof["height"])
    if angle == 90:
        return _profile(prof, h, w, fy, fx, h - cy, cx)
    if angle == -90:
        return _profile(prof, h, w, fy, fx, cy, w - cx)
    return _profile(prof, w, h, fx, fy, w - cx, h - cy)


def rotate(a: np.ndarray, angle: int) -> np.ndarray:
    """rotation_filter::rotate_frame: 90 clockwise, -90 counter-clockwise, or 180."""
    return np.ascontiguousarray(np.rot90(a, {90: -1, -90: 1, 180: 2}[angle]))


def align_to(z: np.ndarray, src: dict, dst: dict, units: float = 0.001) -> np.ndarray:
    """align_z_to_other (librealsense align.cpp L50-L121) for the identity depth-to-colour
    extrinsic: every non-zero depth pixel's corners (x -/+ 0.5, y -/+ 0.5), deprojected at its
    depth through `src` and projected through `dst`, rounded (int(p + 0.5)), bound the rectangle
    it writes; a pixel whose rectangle leaves the image writes nothing, and where rectangles
    overlap the nearest depth wins. Float32 arithmetic, as librealsense's."""
    f32 = np.float32
    sfx, sfy, scx, scy = (f32(v) for v in _intrinsics(src))
    dfx, dfy, dcx, dcy = (f32(v) for v in _intrinsics(dst))
    width, height = int(dst["width"]), int(dst["height"])
    ys, xs = np.nonzero(z)
    raw = z[ys, xs]
    depth = f32(units) * raw.astype(f32)

    def corner(offset):
        px, py = xs.astype(f32) + f32(offset), ys.astype(f32) + f32(offset)
        u = (depth * ((px - scx) / sfx)) / depth * dfx + dcx
        v = (depth * ((py - scy) / sfy)) / depth * dfy + dcy
        return (u + f32(0.5)).astype(np.int64), (v + f32(0.5)).astype(np.int64)

    x0, y0 = corner(-0.5)
    x1, y1 = corner(0.5)
    keep = (x0 >= 0) & (y0 >= 0) & (x1 < width) & (y1 < height)
    x0, y0, x1, y1, raw = x0[keep], y0[keep], x1[keep], y1[keep], raw[keep]
    out = np.full(width * height, 1 << 16, np.int32)
    if raw.size:
        for dy in range(int((y1 - y0).max()) + 1):
            for dx in range(int((x1 - x0).max()) + 1):
                m = (dy <= y1 - y0) & (dx <= x1 - x0)
                np.minimum.at(out, (y0[m] + dy) * width + x0[m] + dx, raw[m])
    out[out == 1 << 16] = 0
    return out.astype(np.uint16).reshape(height, width)


#: librealsense's colour maps in color_scheme order (colorizer.cpp L16-L151): their control
#: colours, evenly spaced over [0, 1], and the steps of each map's table
COLOR_MAPS = (
    ((0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0), (50, 0, 0)),
    ((30, 77, 203), (25, 60, 192), (45, 117, 220), (204, 108, 191), (196, 57, 178), (198, 33, 24)),
    ((255, 255, 255), (0, 0, 0)),
    ((0, 0, 0), (255, 255, 255)),
    ((0, 0, 204), (204, 230, 255), (255, 255, 153), (170, 255, 128), (0, 153, 0), (230, 242, 255)),
    ((230, 247, 255), (0, 92, 230), (0, 179, 179), (0, 51, 153), (0, 5, 15)),
    ((255, 255, 230), (255, 204, 0), (255, 136, 77), (255, 51, 0), (128, 0, 0), (10, 0, 0)),
    ((255, 255, 255), (0, 0, 0)),
    ((255, 255, 255), (0, 0, 0)) * 25,
    ((255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255),
     (255, 0, 0)),
)
COLOR_MAP_STEPS = (4000,) * 7 + (6, 4000, 4000)


@functools.lru_cache(maxsize=None)
def color_table(index: int) -> np.ndarray:
    """color_map::initialize (colorizer.h): steps + 1 colours sampled evenly over the map's keys,
    each its control colour at a key and linearly interpolated between two, in float32."""
    f32 = np.float32
    cols = np.array(COLOR_MAPS[index], f32)
    steps, n = COLOR_MAP_STEPS[index], len(cols)
    keys = np.arange(n, dtype=f32) / f32(n - 1)
    x = keys[0] + np.arange(steps + 1, dtype=f32) / f32(steps) * (keys[-1] - keys[0])
    hi = np.clip(np.searchsorted(keys, x, side="right"), 1, n - 1)
    lo = hi - 1
    t = ((x - keys[lo]) / (keys[hi] - keys[lo]))[:, None]
    out = cols[hi] * t + cols[lo] * (f32(1) - t)
    exact = np.searchsorted(keys, x)
    at_key = keys[np.minimum(exact, n - 1)] == x
    out[at_key] = cols[exact[at_key]]
    return out


class Colorizer:
    """librealsense's colorizer (colorizer.cpp, colorizer.h): a Z16 depth as RGB8, black where
    there is no depth. With histogram equalization each pixel takes the share of non-zero pixels
    at its depth or nearer, otherwise its depth's place between the min and max distance (m);
    that value in [0, 1] picks the colour of the map's table (truncated). Its options as the
    driver sets them: visual_preset (Dynamic, Fixed, Near, Far) sets the equalization, map and
    distances; a min or max distance turns equalization off, a min above the max moves the max
    to 16 and a max below the min moves the min to 0. Computed on the published millimetres
    (`units`), the depth the simulation renders: the record gives no D405 depth unit."""

    def __init__(self):
        self.equalize, self.map_index, self.preset = True, 0, 0
        self.min, self.max = np.float32(0.0), np.float32(6.0)

    def set(self, option: str, value) -> None:
        if option == "visual_preset":
            self.preset = int(value)
            self.equalize, self.map_index = self.preset == 0, 1 if self.preset == 2 else 0
            if self.preset:
                self.min, self.max = (np.float32(x) for x in ((0, 6), (0.3, 1.5), (1, 16))[self.preset - 1])
        elif option == "color_scheme":
            self.map_index = int(value)
        elif option == "histogram_equalization_enabled":
            self.equalize = bool(value)
        elif option == "min_distance":
            if self.max < np.float32(value):
                self.max = np.float32(16.0)
            self.min, self.equalize = np.float32(value), False
        elif option == "max_distance":
            if self.min > np.float32(value):
                self.min = np.float32(0.0)
            self.max, self.equalize = np.float32(value), False

    def colorize(self, z: np.ndarray, units: float = 0.001) -> np.ndarray:
        f32 = np.float32
        table = color_table(self.map_index)
        with np.errstate(invalid="ignore", divide="ignore"):
            if self.equalize:
                counts = np.bincount(z.ravel(), minlength=0x10000)
                hist = np.cumsum(counts)
                hist[1:] -= counts[0]
                value = hist[z].astype(f32) / f32(hist[0xFFFF])
            elif self.min >= self.max:
                value = np.zeros(z.shape, f32)
            else:
                value = (z.astype(f32) * f32(units) - self.min) / (self.max - self.min)
        index = (np.clip(np.nan_to_num(value), f32(0), f32(1)) * f32(len(table) - 1)).astype(np.int64)
        rgb = table[index].astype(np.uint8)
        rgb[z == 0] = 0
        return rgb


def _processes(values: dict, block: str, stream: int, fmt: int, index: int = 0) -> bool:
    """A stream-filter processing block's choice of frames: its stream_filter,
    stream_format_filter and stream_index_filter options (0, 0, -1: any)."""
    s, f, i = (values[f"{block}.{o}"] for o in ("stream_filter", "stream_format_filter",
                                               "stream_index_filter"))
    return s in (0, stream) and f in (0, fmt) and i in (-1, index)


class RealSenseD405:
    """The camera's behaviour on an rclpy `node` (created as `/camera/camera`) for the interface
    `iface`: publishers for the recorded streams of the enabled sensors, one callback per
    rendered frame of each of the two model cameras, and the driver's functions for its
    parameters (`set_parameter`)."""

    def __init__(self, node, iface: dict):
        from sensor_msgs.msg import CameraInfo

        self.node = node
        self.iface = iface
        self.color = camera_row(iface, COLOR_IMAGE)
        self.depth = camera_row(iface, DEPTH_IMAGE)
        self.rect = camera_row(iface, RECT_IMAGE)
        self.depth_range = tuple(float(x) for x in self.depth["range_m"])
        self.rect_range = tuple(float(x) for x in self.rect["range_m"])
        self.rows = {t["name"]: t for t in common.served(iface.get("topics"))}
        #: the driver's parameter values, as its functions have taken them
        self.values = {r["name"]: r["value"] for r in common.params_of(iface, NODE)}
        self.colorizer = Colorizer()
        for option in ("visual_preset", "color_scheme", "histogram_equalization_enabled"):
            self.colorizer.set(option, self.values[f"colorizer.{option}"])
        self.colorizer.min, self.colorizer.max = (np.float32(self.values[f"colorizer.{o}_distance"])
                                                  for o in ("min", "max"))
        tf_rows = [r for r in common.served(iface.get("tf")) if r.get("publisher") == NODE]
        parent = {r["child"]: r["parent"] for r in tf_rows}
        #: each stream's two static transforms: to its frame, and on to its optical frame
        self.tf_frames = {s: {c["frame_id"], parent.get(c["frame_id"])}
                          for s, c in (("color", self.color), ("depth", self.rect))}
        self.tf_rows = tf_rows
        self.infos = {c["info_topic"]: CameraInfo() for c in (self.color, self.depth, self.rect)}
        self.pubs = {}
        self.tf_pub = None
        self.state = threading.RLock()       # guards values, publishers, infos and the colorizer
        self._start_publishers()
        self.frames = {"color": 0, "depth": 0}
        self.lock = threading.Lock()
        self.subs = []
        self.running = False
        self.streams = threading.Lock()      # guards `subs`, `running` and `resets`
        self.resets = 0                      # hw_resets so far: the newest owns the restart
        self.link = None
        self.t0 = time.time()        # the device clock's zero: when the node started it

    # ------------------------------------------------------------------ publishers

    def _stream_topics(self) -> dict:
        """Each enabled stream's topics and message types (startPublishers, rs_node_setup.cpp):
        its image, camera info and metadata; the colour's depth-to-colour extrinsics and, with
        align_depth.enable, the depth aligned to it."""
        from realsense2_camera_msgs.msg import Extrinsics, Metadata
        from sensor_msgs.msg import CameraInfo, Image

        out = {}
        if self.values["enable_color"]:
            out.update({COLOR_IMAGE: Image, self.color["info_topic"]: CameraInfo,
                        METADATA["color"]: Metadata, EXTRINSICS: Extrinsics})
            if self.values["align_depth.enable"]:
                out.update({DEPTH_IMAGE: Image, self.depth["info_topic"]: CameraInfo})
        if self.values["enable_depth"]:
            out.update({RECT_IMAGE: Image, self.rect["info_topic"]: CameraInfo,
                        METADATA["depth"]: Metadata})
        return {t: typ for t, typ in out.items() if t in self.rows}

    def _start_publishers(self):
        """startPublishers for the enabled streams, their camera infos those of the unprocessed
        profiles; the extrinsics, published once, latched; and the enabled streams' static
        transforms on a new latched /tf_static publisher (restartStaticTransformBroadcaster)."""
        for topic, typ in self._stream_topics().items():
            self.pubs[topic] = self.node.create_publisher(
                typ, topic, qos_of(self.rows[topic], 1 if topic == EXTRINSICS else 10))
        for cam in (self.color, self.depth, self.rect):
            info = fill_camera_info(self.infos[cam["info_topic"]], cam)
            info.header.frame_id = cam["frame_id"]
        if EXTRINSICS in self.pubs:
            publish_extrinsics(self.pubs[EXTRINSICS])
        if self.tf_pub is not None:
            self.node.destroy_publisher(self.tf_pub)
        frames = set().union(*(self.tf_frames[s] for s in ("color", "depth")
                               if self.values[f"enable_{s}"]))
        self.tf_pub = static_transforms(self.node, [r for r in self.tf_rows if r["child"] in frames])

    def _stop_publishers(self):
        for pub in self.pubs.values():
            self.node.destroy_publisher(pub)
        self.pubs = {}

    def _update_sensors(self, restart: bool):
        """updateSensors: the sensor's publishers stopped and started for the wanted streams and,
        when the wanted streams changed (`restart`), the sensor itself stopped and started."""
        with self.streams:
            if restart and self.running:
                self._unsubscribe()
            with self.state:
                self._stop_publishers()
                self._start_publishers()
            if restart and self.running:
                self._subscribe()

    def set_parameter(self, name: str, value):
        """The driver's function for an accepted set of `name`: its value is the driver's from
        then on; a stream switched on or off restarts the sensor, align_depth.enable re-creates
        the publishers, a colorizer option goes to the colorizer."""
        with self.state:
            old, self.values[name] = self.values.get(name), value
            block, _, option = name.partition(".")
            if block == "colorizer" and option != "enable":
                self.colorizer.set(option, value)
        if name in ("enable_color", "enable_depth") and value != old:
            self._update_sensors(restart=True)
        elif name == "align_depth.enable":
            self._update_sensors(restart=False)

    # ------------------------------------------------------------------ streams

    def _subscribe(self):
        c, r = self.color, self.rect
        if self.values["enable_color"]:
            self.subs.append(self.link.subscribe(
                "camera", float(c["rate"]), self.on_frame, camera=c["frame_id"],
                width=int(c["width"]), height=int(c["height"]), rgb=True, depth=True))
        if self.values["enable_depth"]:
            self.subs.append(self.link.subscribe(
                "camera", float(r["rate"]), self.on_rect_frame, camera=r["frame_id"],
                width=int(r["width"]), height=int(r["height"]), rgb=False, depth=True))

    def _unsubscribe(self):
        subs, self.subs = self.subs, []
        for sub in subs:
            self.link.unsubscribe(sub)

    def start(self, link):
        """The enabled streams, once: a camera already streaming keeps its streams."""
        with self.streams:
            self.link = link
            if self.running:
                return
            self.running = True
            self._subscribe()

    def stop(self):
        with self.streams:
            self.running = False
            self._unsubscribe()

    def _count(self, stream: str) -> int:
        with self.lock:
            self.frames[stream] += 1
            return self.frames[stream]

    def _send(self, cam: dict, prof: dict, stamp, make):
        """publishFrame on `cam`'s topics for a frame of profile `prof`: the image, made by
        `make` -> (data, encoding, step, width, height) only while its topic has a subscriber,
        and the camera info while its topic has one, refreshed from the frame's profile when
        its width differs from the info's (base_realsense_node.cpp publishFrame)."""
        pub = self.pubs.get(cam["image_topic"])
        if pub is not None and pub.get_subscription_count():
            from sensor_msgs.msg import Image

            img = Image()
            img.header.stamp = stamp
            img.header.frame_id = cam["frame_id"]
            img.data, img.encoding, img.step, img.width, img.height = make()
            img.is_bigendian = 0
            pub.publish(img)
        pub = self.pubs.get(cam["info_topic"])
        if pub is not None and pub.get_subscription_count():
            info = self.infos[cam["info_topic"]]
            if info.width != int(prof["width"]):
                fill_camera_info(info, prof)
            info.header.stamp = stamp
            pub.publish(info)

    def _metadata(self, stream, number, cam, hd, stamp):
        pub = self.pubs.get(METADATA[stream])
        if pub is None or pub.get_subscription_count() == 0:
            return
        from realsense2_camera_msgs.msg import Metadata

        msg = Metadata()
        msg.header.stamp = stamp
        msg.header.frame_id = cam["frame_id"]
        hw_us = int((hd["stamp"] - self.t0) * 1e6) % (1 << 32)
        msg.json_data = metadata_json(number, hd["stamp"], hw_us, time.time(),
                                      hd["width"] * hd["height"] * 2)
        pub.publish(msg)

    def _rotation(self) -> int:
        v = self.values
        return int(v["rotation_filter.rotation"]) if v["rotation_filter.enable"] else 0

    def _depth_filters(self, z, prof):
        """The frameset's depth through the enabled filters before align, in the driver's order
        (setupFilters: decimation, hole filling, rotation; the frame left as it is where `z` is
        None): (depth, profile)."""
        v = self.values
        if v["decimation_filter.enable"] and _processes(v, "decimation_filter", DEPTH_STREAM, Z16):
            n = int(v["decimation_filter.filter_magnitude"])
            prof, z = decimated(prof, n), None if z is None else decimate(z, n)
        if v["hole_filling_filter.enable"] and z is not None \
                and _processes(v, "hole_filling_filter", DEPTH_STREAM, Z16):
            z = fill_holes(z, int(v["hole_filling_filter.holes_fill"]))
        angle = self._rotation()
        if angle:
            prof, z = rotated(prof, angle), None if z is None else rotate(z, angle)
        return z, prof

    def _depth_image(self, z):
        """A depth frame's image: 16UC1, or RGB8 through the colorizer while it is enabled."""
        h, w = z.shape
        if self.values["colorizer.enable"]:
            return self.colorizer.colorize(z).tobytes(), "rgb8", w * 3, w, h
        return z.tobytes(), self.rect["encoding"], w * 2, w, h

    def on_frame(self, hd, payload):
        """One render of the colour camera: width x height rgb (uint8) then depth (float32, m):
        the colour stream, rotated by an enabled rotation filter, and, with align_depth.enable
        and the depth stream on, the frame's depth through the filters, aligned to the colour
        and colorized by an enabled colorizer (frame_callback)."""
        w, h = hd["width"], hd["height"]
        n = w * h
        stamp = _time(hd["stamp"])
        number = self._count("color")
        with self.state:
            angle = self._rotation()
            cprof = rotated(self.color, angle) if angle else self.color

            def color():
                rgb = np.frombuffer(payload[:n * 3], np.uint8).reshape(h, w, 3)
                rgb = rotate(rgb, angle) if angle else rgb
                data, step = encode(rgb, self.color["encoding"])
                return data, self.color["encoding"], step, rgb.shape[1], rgb.shape[0]

            def aligned():
                z = depth_mm(np.frombuffer(payload[n * 3:n * 3 + n * 4], np.float32).reshape(h, w),
                             self.depth_range)
                z, dprof = self._depth_filters(z, self.rect)
                return self._depth_image(z if same_geometry(dprof, cprof) else align_to(z, dprof, cprof))

            self._send(self.color, cprof, stamp, color)
            self._metadata("color", number, self.color, hd, stamp)
            if self.values["align_depth.enable"] and self.values["enable_depth"]:
                self._send(self.depth, cprof, stamp, aligned)

    def on_rect_frame(self, hd, payload):
        """One render of the depth camera: width x height depth (float32, m): the depth stream.
        With align_depth.enable the driver sends the frame as it came (colorized by an enabled
        colorizer); without a colour stream to align to, the filtered frame first. Without it,
        the filtered frame (frame_callback)."""
        w, h = hd["width"], hd["height"]
        stamp = _time(hd["stamp"])
        number = self._count("depth")
        depth = functools.lru_cache(maxsize=1)(lambda: depth_mm(
            np.frombuffer(payload[:w * h * 4], np.float32).reshape(h, w), self.rect_range))
        with self.state:
            v = self.values
            if not v["align_depth.enable"] or not v["enable_color"]:
                _, prof = self._depth_filters(None, self.rect)
                self._send(self.rect, prof, stamp,
                           lambda: self._depth_image(self._depth_filters(depth(), self.rect)[0]))
                self._metadata("depth", number, self.rect, hd, stamp)
            if v["align_depth.enable"]:
                self._send(self.rect, self.rect, stamp, lambda: self._depth_image(depth()))
                self._metadata("depth", number, self.rect, hd, stamp)

    # ------------------------------------------------------------------ services

    def hw_reset(self, req, res):
        """The sensors stop and the device resets; the node starts the streams of the
        re-enumerated device once it is back, REENUMERATION_S later. One restart is pending
        at a time: a reset before the device is back moves it to REENUMERATION_S after that
        reset, and the streams start once."""
        delay = REENUMERATION_S
        with self.streams:
            self.resets += 1
            mine = self.resets

        def restart():
            time.sleep(delay)
            with self.streams:
                if mine != self.resets:
                    return          # a later reset restarts the device
            with self.lock:
                self.frames = {"color": 0, "depth": 0}
            if self.link is not None and not self.link.lost.is_set():
                self.start(self.link)

        self.stop()
        threading.Thread(target=restart, daemon=True, name="d405-reset").start()
        return res

    @staticmethod
    def device_info(req, res):
        res.device_name = DEVICE_NAME
        res.serial_number = res.firmware_version = res.usb_type_descriptor = ""
        res.firmware_update_id = res.physical_port = ""
        res.sensors = SENSORS
        return res

    @staticmethod
    def calib_config(req, res):
        res.success = False
        res.error_message = f"Exception occurred: {CALIB_CONFIG_ERROR}"
        return res


def static_transforms(node, rows: list):
    """The driver's static transforms of the given recorded `tf` rows on /tf_static, once,
    latched (transient local, as tf2_ros' StaticBroadcasterQoS)."""
    from geometry_msgs.msg import TransformStamped
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
    from tf2_msgs.msg import TFMessage

    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(TFMessage, "/tf_static", qos)
    stamp = node.get_clock().now().to_msg()
    msg = TFMessage()
    for row in rows:
        ts = TransformStamped()
        ts.header.stamp = stamp
        ts.header.frame_id, ts.child_frame_id = row["parent"], row["child"]
        x, y, z = row["xyz"]
        ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = x, y, z
        qx, qy, qz, qw = common.rpy_to_quat(*row["rpy"])
        ts.transform.rotation.x, ts.transform.rotation.y = qx, qy
        ts.transform.rotation.z, ts.transform.rotation.w = qz, qw
        msg.transforms.append(ts)
    pub.publish(msg)
    return pub


def publish_extrinsics(pub):
    """extrinsics/depth_to_color: identity, the recorded estimate (Intel's D405 description
    places the colour frame at the depth frame; the unit's factory extrinsic is in no pinned
    source)."""
    from realsense2_camera_msgs.msg import Extrinsics

    pub.publish(Extrinsics(rotation=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                           translation=[0.0, 0.0, 0.0]))


def services(node, cam: RealSenseD405, iface: dict) -> list:
    """The recorded services of the node, answered by the camera."""
    served = {s["name"] for s in common.services_of(iface, NODE)}
    out = []
    if SERVICES["hw_reset"] in served:
        from std_srvs.srv import Empty

        out.append(node.create_service(Empty, SERVICES["hw_reset"], cam.hw_reset))
    if served & {SERVICES["device_info"], SERVICES["calib_config_read"],
                 SERVICES["calib_config_write"]}:
        from realsense2_camera_msgs.srv import CalibConfigRead, CalibConfigWrite, DeviceInfo

        for key, typ, fn in (("device_info", DeviceInfo, cam.device_info),
                             ("calib_config_read", CalibConfigRead, cam.calib_config),
                             ("calib_config_write", CalibConfigWrite, cam.calib_config)):
            if SERVICES[key] in served:
                out.append(node.create_service(typ, SERVICES[key], fn))
    return out


def triggered_calibration(node, iface: dict):
    """The recorded action: every goal and cancel accepted; every goal aborts (the on-chip
    calibration is the device's)."""
    if ACTION not in {a["name"] for a in common.served(iface.get("actions"))}:
        return None
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from realsense2_camera_msgs.action import TriggeredCalibration

    def execute(goal_handle):
        result = TriggeredCalibration.Result()
        result.success = False
        result.calibration = "{}"
        result.error_msg = f"TriggeredCalibrationExecute: Aborted. Error: {CALIBRATION_ABORT}"
        goal_handle.abort()
        return result

    return ActionServer(node, TriggeredCalibration, ACTION, execute_callback=execute,
                        goal_callback=lambda goal: GoalResponse.ACCEPT,
                        cancel_callback=lambda handle: CancelResponse.ACCEPT)


def main() -> int:
    import rclpy

    iface = common.interface()
    rclpy.init()
    node = camera_node(iface)
    declare_parameters(node, iface)
    cam = RealSenseD405(node, iface)
    node.on_set = cam.set_parameter
    services(node, cam, iface)
    triggered_calibration(node, iface)
    link = common.SimLink(on_lost=lambda: None)
    common.exit_when_lost(link)
    cam.start(link)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
