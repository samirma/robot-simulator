"""Validator for robots_specs/<id>/ros.yml and ros2.yml (schema version 1, SCHEMA.md), and
for an estimated `<id>/action_groups.yml`.

    python robots_specs/tests/schema.py robots_specs/*/ros*.yml robots_specs/*/action_groups.yml

`validate(path)` returns a list of error strings; empty means valid. PyYAML only.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import yaml

BASES = {"source", "manufacturer", "measured", "estimate", "uncalibrated"}
MOTIONS = {"drive", "walk", "arm", "gripper", "head", "action_group"}
VELOCITY_MOTIONS = {"drive", "walk"}
ROS1_TYPE = re.compile(r"^[A-Za-z][\w]*/[A-Za-z][\w]*$")
ROS2_TYPE = {
    "msg": re.compile(r"^[A-Za-z][\w]*/msg/[A-Za-z][\w]*$"),
    "srv": re.compile(r"^[A-Za-z][\w]*/srv/[A-Za-z][\w]*$"),
    "action": re.compile(r"^[A-Za-z][\w]*/action/[A-Za-z][\w]*$"),
}
NAME = re.compile(r"^/[A-Za-z0-9_/~]*$")
#: Message types that carry a std_msgs/Header: their `out` rows record the frame_id (SCHEMA.md).
STAMPED = {"Image", "CompressedImage", "CameraInfo", "LaserScan", "PointCloud", "PointCloud2", "Imu",
           "MagneticField", "Range", "JointState", "Odometry", "OccupancyGrid", "OccupancyGridUpdate", "Path",
           "PoseStamped", "PoseWithCovarianceStamped", "PointStamped", "PolygonStamped", "PoseArray", "Marker",
           "Joy", "DiagnosticArray", "GoalStatusArray", "Packet", "Sbus", "Metadata", "RGBD", "ArmStatus",
           "JointMotorState"}
#: ROS 1 actionlib's wrapped action messages (<Action>ActionGoal, ...Feedback, ...Result) carry a header too.
STAMPED_SUFFIXES = ("ActionGoal", "ActionFeedback", "ActionResult")


def _stamped(t) -> bool:
    leaf = str(t or "").rsplit("/", 1)[-1]
    return leaf in STAMPED or leaf.endswith(STAMPED_SUFFIXES)
BOOT_ROW_KEYS = {"source", "path", "role"}
FEEDBACK_KEYS = {"name", "field", "notes"}


class _Errors(list):
    def need(self, cond, msg):
        if not cond:
            self.append(msg)
        return cond


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _type_ok(dialect: str, kind: str, t) -> bool:
    if not isinstance(t, str):
        return False
    if dialect == "ros1":
        return bool(ROS1_TYPE.match(t))
    return bool(ROS2_TYPE[kind].match(t))


def _pose_ok(row) -> bool:
    return (isinstance(row.get("xyz"), list) and len(row["xyz"]) == 3
            and all(_is_num(v) for v in row["xyz"])
            and isinstance(row.get("rpy"), list) and len(row["rpy"]) == 3
            and all(_is_num(v) for v in row["rpy"]))


def _rate_ok(r) -> bool:
    return r == "non_periodic" or (_is_num(r) and r > 0)


COMMAND_KEYS = {"fields", "watchdog", "stop", "notes"}


def motion_endpoints(doc: dict) -> set:
    """Every recorded endpoint a motion commands or stops with (`command`, its `alternative` and
    `also` where they name an endpoint, and `stop`): their units, limits and watchdog are the
    motion's (SCHEMA.md, Command inputs). Prose naming other endpoints does not count."""
    names = {r.get("name") for k in ("topics", "services", "actions") for r in doc.get(k) or []
             if isinstance(r, dict)}
    out = set()
    for m in doc.get("motions") or []:
        if not isinstance(m, dict):
            continue
        cmd = m.get("command") or {}
        out.add(cmd.get("name"))
        for k in ("alternative", "also"):
            v = cmd.get(k)
            for x in (v if isinstance(v, list) else [v]):
                out.add(x.get("name") if isinstance(x, dict) else x)
        if isinstance(m.get("stop"), dict):
            out.add(m["stop"].get("name"))
    return out & names


def _check_watchdog(e: "_Errors", w: str, wd) -> None:
    """A command's watchdog (SCHEMA.md, motions[].watchdog): measured on the real robot (method,
    date, and the interval when present) or, until then, derived from the pinned sources and
    labelled so (method says "derived from source", "not measured"; source lines cited)."""
    if not e.need(isinstance(wd, dict), f"{w} missing"):
        return
    if e.need(isinstance(wd.get("present"), bool), f"{w}.present must be a bool"):
        if wd["present"]:
            e.need(_is_num(wd.get("interval_s")) and wd["interval_s"] > 0,
                   f"{w}.interval_s must be a number when present")
    e.need(wd.get("basis") in ("source", "measured"), f"{w}.basis must be source|measured")
    method = wd.get("method")
    e.need(isinstance(method, str) and method, f"{w}.method missing")
    e.need(wd.get("date") is not None, f"{w}.date missing")
    if wd.get("basis") == "source":
        text = str(method).lower()
        e.need("derived from" in text and "source" in text and "not measured" in text,
               f"{w}: a watchdog derived from source is labelled 'derived from source, not measured' "
               "in its method (SCHEMA.md)")
        e.need(bool(wd.get("source")), f"{w}: a watchdog derived from source cites its source lines")


#: rcl_interfaces ParameterType names a descriptor's `type` takes, and the YAML value each one holds.
PARAM_TYPES = {"bool": bool, "integer": int, "double": (int, float), "string": str, "byte_array": list,
               "bool_array": list, "integer_array": list, "double_array": list, "string_array": list}
DESCRIPTOR_KEYS = {"type", "description", "additional_constraints", "read_only", "dynamic_typing",
                   "integer_range", "floating_point_range", "basis", "source", "notes"}


def _check_descriptor(e: "_Errors", w: str, d, value) -> None:
    """parameters[].descriptor (SCHEMA.md, ROS 2): the ParameterDescriptor the node declares the
    parameter with, keyed as rcl_interfaces names it; a range is {from_value, to_value, step} and
    holds the boot value; an estimated descriptor (a range the device supplies) says why and cites
    its source."""
    if not e.need(isinstance(d, dict) and set(d) <= DESCRIPTOR_KEYS,
                  f"{w} must be a map of {sorted(DESCRIPTOR_KEYS)}"):
        return
    e.need(d.get("type") in PARAM_TYPES, f"{w}.type must be one of {sorted(PARAM_TYPES)}")
    for k in ("read_only", "dynamic_typing"):
        e.need(isinstance(d.get(k), bool), f"{w}.{k} must be a bool")
    for k in ("description", "additional_constraints"):
        e.need(k not in d or isinstance(d[k], str), f"{w}.{k} must be a string")
    ranges = [k for k in ("integer_range", "floating_point_range") if k in d]
    e.need(len(ranges) <= 1, f"{w}: at most one of integer_range and floating_point_range")
    for k in ranges:
        r = d[k]
        if not e.need(isinstance(r, dict) and set(r) == {"from_value", "to_value", "step"}
                      and all(_is_num(x) for x in r.values()) and r["from_value"] <= r["to_value"]
                      and r["step"] >= 0, f"{w}.{k} must be {{from_value, to_value, step}}, from <= to, step >= 0"):
            continue
        if _is_num(value):
            e.need(r["from_value"] - 1e-9 <= value <= r["to_value"] + 1e-9,
                   f"{w}.{k}: the recorded value {value} is outside [{r['from_value']}, {r['to_value']}]")
    e.need(d.get("basis", "source") in ("source", "estimate"), f"{w}.basis must be source or estimate")
    if d.get("basis") == "estimate":
        e.need(isinstance(d.get("notes"), str) and "estimate" in d["notes"].lower() and bool(d.get("source")),
               f"{w}: an estimated descriptor says so, and why, in its notes and cites its source")


def _movable_joints(urdf_path: Path) -> set:
    import xml.etree.ElementTree as ET

    return {j.get("name") for j in ET.parse(urdf_path).getroot().iter("joint")
            if j.get("type") in ("revolute", "continuous", "prismatic")}


def _check_joint_directions(e: "_Errors", p: str, rows, urdf_path: Path, src_ids: set) -> None:
    """model.joint_directions (SCHEMA.md): rows {joints, direction +-1, basis, source?, notes?},
    every movable URDF joint in exactly one row; a row that is not an estimate cites its
    sources (pinned URLs or recorded source ids), an estimate says why in its notes."""
    w = f"{p}: model.joint_directions"
    if not e.need(isinstance(rows, list) and rows, f"{w} must be a non-empty list of rows"):
        return
    seen = []
    for i, r in enumerate(rows):
        wi = f"{w}[{i}]"
        if not e.need(isinstance(r, dict) and set(r) <= {"joints", "direction", "basis", "source", "notes"},
                      f"{wi} must be a {{joints, direction, basis, source?, notes?}} row"):
            continue
        joints = r.get("joints")
        e.need(isinstance(joints, list) and joints and all(isinstance(j, str) for j in joints),
               f"{wi}.joints must be a list of joint names")
        seen += joints if isinstance(joints, list) else []
        e.need(r.get("direction") in (1, -1) and not isinstance(r.get("direction"), bool),
               f"{wi}.direction must be 1 or -1")
        e.need(r.get("basis") in BASES - {"uncalibrated"}, f"{wi}.basis must be source|manufacturer|measured|estimate")
        srcs = r.get("source")
        srcs = [srcs] if isinstance(srcs, str) else srcs
        if r.get("basis") == "estimate":
            e.need(isinstance(r.get("notes"), str) and "estimate" in r["notes"].lower(),
                   f"{wi}: an estimated direction says so, and why, in its notes")
        else:
            e.need(isinstance(srcs, list) and srcs, f"{wi} ({r.get('basis')}) cites no source")
        for s in srcs or []:
            e.need(isinstance(s, str) and (s in src_ids or re.match(r"^https?://", s) and
                                           ("/blob/" not in s or re.search(r"/blob/[0-9a-f]{7,40}/", s))),
                   f"{wi}: source {s!r} is not a recorded source id or a pinned URL")
    dup = sorted({j for j in seen if seen.count(j) > 1})
    e.need(not dup, f"{w}: joints in more than one row: {dup}")
    try:
        movable = _movable_joints(urdf_path)
    except (OSError, Exception) as exc:  # noqa: BLE001
        e.append(f"{w}: cannot read the URDF {urdf_path.name}: {exc}")
        return
    e.need(set(seen) == movable,
           f"{w}: must list every movable URDF joint once (missing {sorted(movable - set(seen))}, "
           f"unknown {sorted(set(seen) - movable)})")


def joint_directions(doc: dict) -> dict:
    """{joint: +-1} from a record's model.joint_directions (empty when it has none)."""
    return {j: int(r["direction"]) for r in (doc.get("model") or {}).get("joint_directions") or []
            for j in r.get("joints") or []}


def validate(path: str | Path) -> list[str]:
    path = Path(path)
    e = _Errors()
    try:
        doc = yaml.safe_load(path.read_text())
    except Exception as exc:  # noqa: BLE001
        return [f"{path}: not YAML: {exc}"]
    if not isinstance(doc, dict):
        return [f"{path}: top level is not a map"]
    p = f"{path.parent.name}/{path.name}"

    e.need(doc.get("schema_version") == 1, f"{p}: schema_version must be 1")
    e.need(doc.get("robot_id") == path.parent.name, f"{p}: robot_id must equal the folder name")
    e.need(isinstance(doc.get("name"), str) and doc["name"], f"{p}: name missing")
    dialect = doc.get("dialect")
    want = {"ros.yml": "ros1", "ros2.yml": "ros2"}.get(path.name)
    e.need(dialect == want, f"{p}: dialect {dialect!r} does not match the filename ({want})")
    if dialect not in ("ros1", "ros2"):
        return list(e)
    e.need(isinstance(doc.get("ros_distribution"), str) and doc["ros_distribution"],
           f"{p}: ros_distribution missing")
    e.need(doc.get("interface_authority") in ("manufacturer", "approved_community"),
           f"{p}: interface_authority must be manufacturer or approved_community")
    # a camera boot is the `camera_boot` map (below); a camera_boot_authority key is refused
    e.need("camera_boot_authority" not in doc,
           f"{p}: camera_boot_authority is not part of the schema: declare the camera boot as "
           "camera_boot {authority, summary, commands, files}"
           + (" (and not both)" if "camera_boot" in doc else ""))

    # sources
    src_ids = set()
    for i, s in enumerate(doc.get("sources") or []):
        w = f"{p}: sources[{i}]"
        if not e.need(isinstance(s, dict), f"{w} not a map"):
            continue
        for k in ("id", "url", "revision", "role"):
            e.need(isinstance(s.get(k), str) and s[k], f"{w}.{k} missing")
        src_ids.add(s.get("id"))
        _check_web_page_source(e, f"{w} ({s.get('id')})", s)
    e.need(src_ids, f"{p}: sources empty")

    # boot
    boot = doc.get("boot") or {}
    e.need(isinstance(boot.get("summary"), str) and boot["summary"], f"{p}: boot.summary missing")
    e.need(isinstance(boot.get("commands"), list) and boot["commands"], f"{p}: boot.commands missing")
    e.need(isinstance(boot.get("launch_files"), list) and boot["launch_files"],
           f"{p}: boot.launch_files missing")
    for k in ("launch_files", "data_files"):
        for i, row in enumerate(boot.get(k) or []):
            e.need(isinstance(row, dict) and row.get("source") in src_ids and row.get("path"),
                   f"{p}: boot.{k}[{i}] needs a known source id and a path")
            if isinstance(row, dict):
                e.need(set(row) <= BOOT_ROW_KEYS and isinstance(row.get("role", ""), str),
                       f"{p}: boot.{k}[{i}] has keys {sorted(set(row) - BOOT_ROW_KEYS)} beyond "
                       f"{{source, path, role}} (an unquoted comma in a flow map?)")
    e.need(isinstance(boot.get("hardware"), str) and boot["hardware"], f"{p}: boot.hardware missing")

    # camera boot: a declared launch beside the boot; its rows carry camera_boot: true
    cb = doc.get("camera_boot")
    if cb is not None and e.need(isinstance(cb, dict), f"{p}: camera_boot must be a map"):
        e.need(cb.get("authority") in ("manufacturer", "approved_community"),
               f"{p}: camera_boot.authority must be manufacturer or approved_community")
        e.need(isinstance(cb.get("summary"), str) and cb["summary"], f"{p}: camera_boot.summary missing")
        e.need(isinstance(cb.get("commands"), list) and cb["commands"], f"{p}: camera_boot.commands missing")
        e.need("launch_files" not in cb, f"{p}: camera_boot lists its files as camera_boot.files")
        e.need(isinstance(cb.get("files"), list) and cb["files"], f"{p}: camera_boot.files missing")
        for i, row in enumerate(cb.get("files") or []):
            e.need(isinstance(row, dict) and row.get("source") in src_ids and row.get("path")
                   and set(row) <= BOOT_ROW_KEYS,
                   f"{p}: camera_boot.files[{i}] needs a known source id and a path, nothing else")
    marked = [r for k in ("nodes", "topics", "services", "actions", "parameters", "tf")
              for r in doc.get(k) or [] if isinstance(r, dict) and "camera_boot" in r]
    marked += [c for c in ((doc.get("sensors") or {}).get("cameras") or [])
               if isinstance(c, dict) and "camera_boot" in c]
    for r in marked:
        e.need(r["camera_boot"] is True, f"{p}: {r.get('name') or r.get('id') or r.get('child')}: "
               "camera_boot must be true when present")
    e.need(not marked or isinstance(cb, dict),
           f"{p}: rows marked camera_boot but no camera_boot is declared")
    if isinstance(cb, dict):
        cams = [c for c in ((doc.get("sensors") or {}).get("cameras") or []) if isinstance(c, dict)]
        e.need(any(c.get("camera_boot") is True for c in cams),
               f"{p}: camera_boot declared but no sensors.cameras row is marked camera_boot")
        # the camera launch belongs to camera_boot, not to boot: refuse a boot command or
        # launch file the camera boot also lists, and a boot command naming the package of
        # a node the camera boot runs
        cb_cmds = {str(c).split("#")[0].strip() for c in cb.get("commands") or []}
        cb_files = {(r.get("source"), r.get("path")) for r in cb.get("files") or []
                    if isinstance(r, dict)}
        cam_pkgs = {n.get("package") for n in doc.get("nodes") or []
                    if isinstance(n, dict) and n.get("camera_boot") is True and n.get("package")}
        for c in boot.get("commands") or []:
            cmd = str(c).split("#")[0].strip()
            words = set(re.split(r"[\s/]+", cmd))
            e.need(cmd not in cb_cmds and not (words & cam_pkgs),
                   f"{p}: boot.commands holds the camera boot's launch {cmd!r}: it belongs in "
                   "camera_boot.commands")
        for r in boot.get("launch_files") or []:
            if isinstance(r, dict):
                e.need((r.get("source"), r.get("path")) not in cb_files,
                       f"{p}: boot.launch_files lists the camera boot's {r.get('path')}: it "
                       "belongs in camera_boot.files")

    # model
    model = doc.get("model") or {}
    for k in ("urdf", "urdf_sha256", "mjcf"):
        e.need(isinstance(model.get(k), str) and model[k], f"{p}: model.{k} missing")
    e.need(isinstance(model.get("mjcf_official"), bool), f"{p}: model.mjcf_official must be a bool")
    us = model.get("urdf_source")
    e.need((isinstance(us, str) and us) or (isinstance(us, dict) and us.get("source") in src_ids
                                            and us.get("path")),
           f"{p}: model.urdf_source must be prose or a {{source, path}} row with a known source id")
    rd = model.get("robot_description")
    if e.need(isinstance(rd, dict), f"{p}: model.robot_description missing"):
        e.need(isinstance(rd.get("published_as"), str) and rd["published_as"],
               f"{p}: model.robot_description.published_as missing")
        c = rd.get("content")
        e.need((isinstance(c, str) and c) or (isinstance(c, dict) and ("file" in c or "generated" in c)),
               f"{p}: model.robot_description.content must be prose or a {{file|generated}} map")
        e.need(isinstance(rd.get("differences_from_model"), list),
               f"{p}: model.robot_description.differences_from_model must be a list")
    if "joint_directions" in model:
        _check_joint_directions(e, p, model["joint_directions"], path.parent / str(model.get("urdf")),
                                src_ids)

    # nodes
    node_names = set()
    for i, n in enumerate(doc.get("nodes") or []):
        w = f"{p}: nodes[{i}]"
        if not e.need(isinstance(n, dict), f"{w} not a map"):
            continue
        e.need(isinstance(n.get("name"), str) and NAME.match(n["name"]), f"{w}.name not a ROS name")
        e.need(n.get("source"), f"{w} ({n.get('name')}) has no source")
        node_names.add(n.get("name"))
    e.need(node_names, f"{p}: nodes empty")

    def check_common(w, row):
        e.need(isinstance(row.get("name"), str) and NAME.match(row["name"]),
               f"{w}.name {row.get('name')!r} not a ROS name")
        e.need(row.get("source"), f"{w} ({row.get('name')}) has no source")
        if "optional" in row:
            e.need(isinstance(row["optional"], bool), f"{w}.optional must be a bool")

    param_keys = {(prm.get("node"), prm.get("name")) for prm in doc.get("parameters") or [] if isinstance(prm, dict)}

    def _check_rate_parameter(w, row, publishers):
        """An optional row whose rate is a parameter's value (the option enabling it sets it) records
        rate: parameter and names that parameter of a publishing node in rate_parameter (SCHEMA.md)."""
        if row.get("rate") != "parameter" and "rate_parameter" not in row:
            return
        e.need(row.get("rate") == "parameter" and row.get("optional") is True,
               f"{w}: rate: parameter (with rate_parameter) is only for an optional row")
        rp = row.get("rate_parameter")
        known = any((n if dialect == "ros2" else None, rp) in param_keys or (None, rp) in param_keys
                    or (n, rp) in param_keys for n in publishers)
        e.need(isinstance(rp, str) and known,
               f"{w}: rate_parameter {rp!r} is not a recorded parameter of a publishing node")

    # topics
    seen = set()
    for i, t in enumerate(doc.get("topics") or []):
        w = f"{p}: topics[{i}]"
        if not e.need(isinstance(t, dict), f"{w} not a map"):
            continue
        check_common(w, t)
        e.need(t.get("name") not in seen, f"{w}: duplicate topic {t.get('name')}")
        seen.add(t.get("name"))
        e.need(_type_ok(dialect, "msg", t.get("type")), f"{w} ({t.get('name')}) bad type {t.get('type')!r}")
        e.need(t.get("direction") in ("in", "out"), f"{w} ({t.get('name')}) direction must be in|out")
        e.need(_rate_ok(t.get("rate")) or t.get("rate") == "parameter",
               f"{w} ({t.get('name')}) rate must be Hz > 0 or non_periodic")
        _check_rate_parameter(w, t, t.get("nodes") or [])
        if _is_num(t.get("rate")):
            e.need(t.get("rate_basis") in BASES, f"{w} ({t.get('name')}) rate_basis missing/invalid")
        nodes = t.get("nodes")
        e.need(isinstance(nodes, list) and nodes, f"{w} ({t.get('name')}) nodes missing")
        for n in nodes or []:
            e.need(n in node_names, f"{w} ({t.get('name')}) node {n} not in nodes")
        if t.get("direction") == "out" and _stamped(t.get("type")):
            e.need(isinstance(t.get("frame_id"), str),
                   f"{w} ({t.get('name')}) carries a header but records no frame_id (\"\" when the publisher sets none)")
            if str(t.get("type", "")).endswith("/Odometry"):
                e.need(isinstance(t.get("child_frame_id"), str), f"{w} ({t.get('name')}) records no child_frame_id")
        if "camera" in t:
            e.need(t["camera"] is True, f"{w}.camera must be true when present")
            e.need(t.get("type") in ("sensor_msgs/Image", "sensor_msgs/msg/Image"),
                   f"{w}: only a raw sensor_msgs Image stream is marked camera")

    for kind, key in (("srv", "services"), ("action", "actions")):
        seen = set()
        for i, s in enumerate(doc.get(key) or []):
            w = f"{p}: {key}[{i}]"
            if not e.need(isinstance(s, dict), f"{w} not a map"):
                continue
            check_common(w, s)
            e.need(s.get("name") not in seen, f"{w}: duplicate {s.get('name')}")
            seen.add(s.get("name"))
            e.need(_type_ok(dialect, kind, s.get("type")), f"{w} ({s.get('name')}) bad type {s.get('type')!r}")
            e.need(s.get("node") in node_names, f"{w} ({s.get('name')}) node {s.get('node')} not in nodes")

    seen = set()
    for i, prm in enumerate(doc.get("parameters") or []):
        w = f"{p}: parameters[{i}]"
        if not e.need(isinstance(prm, dict), f"{w} not a map"):
            continue
        e.need(isinstance(prm.get("name"), str) and prm["name"], f"{w}.name missing")
        e.need("value" in prm, f"{w} ({prm.get('name')}) value missing")
        e.need(prm.get("source"), f"{w} ({prm.get('name')}) has no source")
        if dialect == "ros2":
            e.need(prm.get("node") in node_names, f"{w} ({prm.get('name')}) node {prm.get('node')} not in nodes")
        else:
            e.need(prm["name"].startswith("/") if isinstance(prm.get("name"), str) else False,
                   f"{w} ({prm.get('name')}) ROS 1 parameter must be a global name")
        k = (prm.get("node"), prm.get("name"))
        e.need(k not in seen, f"{w}: duplicate parameter {k}")
        seen.add(k)
        if dialect == "ros2":
            _check_descriptor(e, f"{w} ({prm.get('name')}) descriptor", prm.get("descriptor"), prm.get("value"))
        else:
            e.need("descriptor" not in prm, f"{w}: a ROS 1 parameter has no descriptor")

    for i, tf in enumerate(doc.get("tf") or []):
        w = f"{p}: tf[{i}]"
        if not e.need(isinstance(tf, dict), f"{w} not a map"):
            continue
        for k in ("parent", "child", "publisher"):
            e.need(isinstance(tf.get(k), str) and tf[k], f"{w}.{k} missing")
        e.need(tf.get("publisher") in node_names, f"{w} publisher {tf.get('publisher')} not in nodes")
        e.need(isinstance(tf.get("static"), bool), f"{w}.static must be a bool")
        e.need(_rate_ok(tf.get("rate")) or tf.get("rate") == "parameter", f"{w}.rate must be Hz or non_periodic")
        _check_rate_parameter(w, tf, [tf.get("publisher")])
        if tf.get("static"):
            e.need(_pose_ok(tf), f"{w} static transform needs xyz and rpy")
        e.need(tf.get("source"), f"{w} has no source")

    topic_names = {t.get("name") for t in doc.get("topics") or [] if isinstance(t, dict)}
    ep_types = {r.get("name"): r.get("type") for k in ("topics", "services", "actions")
                for r in doc.get(k) or [] if isinstance(r, dict)}
    all_eps = set(ep_types)

    motion_ids = set()
    for i, m in enumerate(doc.get("motions") or []):
        w = f"{p}: motions[{i}]"
        if not e.need(isinstance(m, dict), f"{w} not a map"):
            continue
        mid = m.get("id")
        e.need(mid in MOTIONS, f"{w}.id {mid!r} not one of {sorted(MOTIONS)}")
        motion_ids.add(mid)
        vel = m.get("velocity_driven")
        e.need(vel is (mid in VELOCITY_MOTIONS), f"{w} ({mid}) velocity_driven must be {mid in VELOCITY_MOTIONS}")
        cmd = m.get("command") or {}
        e.need(cmd.get("interface") in ("topic", "service", "action"), f"{w} ({mid}) command.interface")
        e.need(cmd.get("name") in all_eps, f"{w} ({mid}) command {cmd.get('name')} is not a recorded endpoint")
        fields = cmd.get("fields")
        e.need(isinstance(fields, list) and fields, f"{w} ({mid}) command.fields missing")
        for j, f in enumerate(fields or []):
            e.need(isinstance(f, dict) and f.get("field") and "unit" in f,
                   f"{w} ({mid}) command.fields[{j}] needs field and unit")
            if isinstance(f, dict) and ("min" in f or "max" in f):
                e.need(_is_num(f.get("min")) and _is_num(f.get("max")) and f["min"] <= f["max"],
                       f"{w} ({mid}) command.fields[{j}] min/max must be numbers, min <= max")
        e.need("example" in cmd, f"{w} ({mid}) command.example missing")
        if "estimated_groups" in cmd:
            e.need((path.parent / str(cmd["estimated_groups"])).is_file(),
                   f"{w} ({mid}) command.estimated_groups {cmd['estimated_groups']} is not in the robot folder")
        if vel:
            stop = m.get("stop") or {}
            e.need(stop.get("name") in all_eps and stop.get("message") is not None
                   and stop.get("type") == ep_types.get(stop.get("name")),
                   f"{w} ({mid}) velocity-driven motion needs a stop command (a recorded endpoint "
                   f"with its recorded type, and a message)")
        else:
            e.need(isinstance(m.get("end_state"), str) and m["end_state"],
                   f"{w} ({mid}) end_state missing")
        _check_watchdog(e, f"{w} ({mid}) watchdog", m.get("watchdog"))
        e.need("feedback" in m, f"{w} ({mid}) feedback missing (use [] and a note when none)")
        for j, fb in enumerate(m.get("feedback") or []):
            e.need(isinstance(fb, dict) and fb.get("name") in all_eps and isinstance(fb.get("field"), str)
                   and set(fb) <= FEEDBACK_KEYS,
                   f"{w} ({mid}) feedback[{j}] must be {{name, field, notes?}} with a recorded endpoint")
    e.need(motion_ids, f"{p}: motions empty")

    in_motions = motion_endpoints(doc)
    for key in ("topics", "services", "actions"):
        for i, r in enumerate(doc.get(key) or []):
            if not isinstance(r, dict) or "command" not in r:
                continue
            w = f"{p}: {key}[{i}] ({r.get('name')}) command"
            e.need(key != "topics" or r.get("direction") == "in", f"{w}: only an `in` topic is a command input")
            e.need(r.get("name") not in in_motions, f"{w}: the endpoint is a motion's command; record it there only")
            c = r["command"]
            if not e.need(isinstance(c, dict) and set(c) <= COMMAND_KEYS,
                          f"{w} must be {{fields, watchdog, stop?, notes?}}"):
                continue
            fields = c.get("fields")
            e.need(isinstance(fields, list), f"{w}.fields must be a list ([] for a request with no field)")
            for j, f in enumerate(fields or []):
                ok = isinstance(f, dict) and f.get("field") and "unit" in f and "min" in f and "max" in f
                if e.need(ok and f.get("source"), f"{w}.fields[{j}] needs field, unit, min, max and source"):
                    lo, hi = f["min"], f["max"]
                    e.need(all(v is None or _is_num(v) for v in (lo, hi)) and
                           (not (_is_num(lo) and _is_num(hi)) or lo <= hi),
                           f"{w}.fields[{j}] min/max must be numbers (min <= max) or null")
                    e.need(None not in (lo, hi) or bool(f.get("notes")),
                           f"{w}.fields[{j}] an unbounded field says so in its notes")
            _check_watchdog(e, f"{w}.watchdog", c.get("watchdog"))

    sensors = doc.get("sensors")
    if e.need(isinstance(sensors, dict), f"{p}: sensors missing"):
        cam_topics = {t.get("name") for t in doc.get("topics") or [] if isinstance(t, dict) and t.get("camera")}
        cams = sensors.get("cameras") or []
        for i, c in enumerate(cams):
            w = f"{p}: sensors.cameras[{i}]"
            e.need(c.get("image_topic") in cam_topics,
                   f"{w} image_topic {c.get('image_topic')} is not a topic marked camera")
            for k in ("width", "height", "rate"):
                e.need(_is_num(c.get(k)) and c[k] > 0, f"{w}.{k} missing")
            e.need(isinstance(c.get("frame_id"), str), f"{w}.frame_id missing")
            intr = c.get("intrinsics") or {}
            e.need(intr.get("basis") in BASES, f"{w}.intrinsics.basis missing")
            mount = c.get("mount") or {}
            e.need(_pose_ok(mount) and mount.get("parent") and mount.get("basis") in BASES,
                   f"{w}.mount needs parent, xyz, rpy, basis")
        e.need({c.get("image_topic") for c in cams} == cam_topics,
               f"{p}: every camera topic needs a sensors.cameras row and vice versa")
        for i, l in enumerate(sensors.get("lidars") or []):
            w = f"{p}: sensors.lidars[{i}]"
            e.need(l.get("topic") in topic_names, f"{w} topic not recorded")
            for k in ("angle_min", "angle_max", "range_min", "range_max", "scan_rate"):
                e.need(_is_num(l.get(k)), f"{w}.{k} missing")
            e.need(l.get("basis") in BASES, f"{w}.basis missing")
            # ydlidar_ros_driver always sizes intensities like ranges: its rows say with what
            pubs = next((t.get("nodes") or [] for t in doc.get("topics") or []
                         if isinstance(t, dict) and t.get("name") == l.get("topic")), [])
            pkgs = {n.get("package") for n in doc.get("nodes") or []
                    if isinstance(n, dict) and n.get("name") in pubs}
            e.need("intensity" in l or "ydlidar_ros_driver" not in pkgs,
                   f"{w}: a ydlidar_ros_driver lidar records its intensity (valid, invalid)")
            if "intensity" in l:
                it = l["intensity"] or {}
                e.need(_is_num(it.get("valid")) and _is_num(it.get("invalid"))
                       and it.get("basis") in BASES and it.get("source"),
                       f"{w}.intensity needs valid, invalid (numbers), basis and source")
        for i, imu in enumerate(sensors.get("imus") or []):
            w = f"{p}: sensors.imus[{i}]"
            e.need(isinstance(imu.get("id"), str) and imu["id"], f"{w}.id missing")
            e.need(imu.get("topic") in topic_names, f"{w} topic {imu.get('topic')} not recorded")
            for k in ("corrected_topic", "filtered_topic"):
                e.need(k not in imu or imu[k] in topic_names, f"{w} {k} {imu.get(k)} not recorded")
            if "accel_calibration" in imu:
                c = imu["accel_calibration"] or {}
                e.need(isinstance(c.get("SM"), list) and len(c["SM"]) == 9 and all(map(_is_num, c["SM"]))
                       and isinstance(c.get("bias"), list) and len(c["bias"]) == 3
                       and all(map(_is_num, c["bias"])) and c.get("basis") in BASES and c.get("source"),
                       f"{w}.accel_calibration needs SM (9 numbers), bias (3), basis and source")
            e.need(isinstance(imu.get("frame_id"), str) and imu["frame_id"], f"{w}.frame_id missing")
            e.need(_is_num(imu.get("rate")) and imu["rate"] > 0, f"{w}.rate must be Hz > 0")
            mount = imu.get("mount") or {}
            e.need(_pose_ok(mount) and mount.get("parent"), f"{w}.mount needs parent, xyz, rpy")
            e.need(imu.get("source"), f"{w} has no source")

    for i, t in enumerate(doc.get("tolerances") or []):
        w = f"{p}: tolerances[{i}]"
        e.need(isinstance(t, dict) and t.get("figure"), f"{w}.figure missing")
        tol = (t or {}).get("tolerance") or {}
        e.need(_is_num(tol.get("absolute")) or _is_num(tol.get("relative")),
               f"{w} needs tolerance.absolute or tolerance.relative")
        e.need((t or {}).get("basis") in ("manufacturer", "estimate"),
               f"{w}.basis must be manufacturer or estimate")
        if (t or {}).get("basis") == "estimate":
            e.need(isinstance(t.get("notes"), str) and t["notes"].strip(),
                   f"{w} ({t.get('figure')}): an estimated tolerance gives its reason in notes")
    e.need(isinstance(doc.get("tolerances"), list), f"{p}: tolerances must be a list")

    # citations: every source is a pinned URL, a zip-member reference or a recorded source id, and
    # no URL outside sources[] is left unpinned (a web page is an archived copy in sources[])
    src_urls = [s.get("url") for s in doc.get("sources") or [] if isinstance(s, dict) and s.get("url")]
    for where, key, val in _strings(doc):
        if where.startswith("sources["):
            continue
        if key == "source" or key.endswith("_source"):
            if where == "model.urdf_source" and not re.match(r"^https?://", val):
                continue    # prose: how a generated URDF was made (SCHEMA.md, model)
            e.need(val in src_ids or "!/" in val or _pinned_url(val, src_urls),
                   f"{p}: {where}: {val[:100]!r} is not a pinned URL, a zip-member reference or a recorded source id")
        for url in re.findall(r"https?://[^\s'\"<>)\]]+", val):
            e.need(_pinned_url(url, src_urls), f"{p}: {where}: unpinned URL {url[:100]}")
    return list(e)


def _strings(o, where="", key=""):
    """(path, key, string) of every string in a record."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _strings(v, f"{where}.{k}" if where else str(k), str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _strings(v, f"{where}[{i}]", key)
    elif isinstance(o, str):
        yield where, key, o


_PINNED = re.compile(r"^https?://(github\.com/[^/]+/[^/]+/(blob|raw|tree|commit)/[0-9a-f]{7,40}([/#]|$)"
                     r"|raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{7,40}/"
                     r"|web\.archive\.org/web/[0-9]{14}(id_)?/)")


_ARCHIVED = re.compile(r"^https://web\.archive\.org/web/([0-9]{14})id_/https?://")
#: hosts whose rows pin their own revision: a repository commit or tag, a Drive file (and its
#: archive members), a Docker image tag
_REVISIONED_HOSTS = {"github.com", "drive.google.com", "hub.docker.com"}


def _check_web_page_source(e: "_Errors", w: str, s: dict) -> None:
    """A sources[] row for a web page with no revision of its own is the Wayback Machine's raw
    copy: url `https://web.archive.org/web/<timestamp>id_/<page>`, revision that timestamp, the
    copy's sha256 and the retrieval date (SCHEMA.md, conventions). A repository, Drive file or
    Docker image pins its own revision; a page built from a repository is pinned by that
    repository's commit; a download is pinned by its file name and sha256."""
    from urllib.parse import unquote, urlparse

    url, rev = s.get("url"), s.get("revision")
    if not (isinstance(url, str) and isinstance(rev, str)):
        return
    m = _ARCHIVED.match(url)
    if m:
        e.need(rev == m.group(1), f"{w}: an archived copy's revision is its snapshot timestamp")
        e.need(re.fullmatch(r"[0-9a-f]{64}", str(s.get("sha256") or "")),
               f"{w}: an archived copy records its sha256")
        e.need(s.get("retrieved"), f"{w}: an archived copy records when it was retrieved")
        return
    parsed = urlparse(url)
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    download = name == rev and "." in name and not name.lower().endswith((".html", ".htm"))
    e.need(parsed.netloc in _REVISIONED_HOSTS or re.fullmatch(r"[0-9a-f]{7,40}", rev) or download,
           f"{w}: a web page with no revision of its own is recorded as the Wayback Machine's raw "
           f"copy (https://web.archive.org/web/<timestamp>id_/<page>), not {url[:90]} at {rev[:40]!r}")
    if download:
        e.need(re.fullmatch(r"[0-9a-f]{64}", str(s.get("sha256") or "")),
               f"{w}: a download records its sha256")


def _pinned_url(url: str, src_urls: list) -> bool:
    """A URL pinned to a revision (a commit, an archived copy) or one a sources[] row records."""
    return bool(_PINNED.match(url)) or any(url.rstrip("/") == u.rstrip("/") for u in src_urls)


def validate_action_groups(path: str | Path) -> list[str]:
    """Check an estimated action-group file (`<id>/action_groups.yml`, SCHEMA.md) against its
    robot's interface file and URDF: every frame's joint targets (recorded init pose plus the
    frame's offsets, the controller's angles) stay, on the URDF axes (model.joint_directions),
    inside the URDF joint limits."""
    import xml.etree.ElementTree as ET

    path = Path(path)
    p = f"{path.parent.name}/{path.name}"
    e = _Errors()
    try:
        doc = yaml.safe_load(path.read_text())
    except Exception as exc:  # noqa: BLE001
        return [f"{p}: not YAML: {exc}"]
    iface_path = next(path.parent.glob("ros*.yml"))
    iface = yaml.safe_load(iface_path.read_text())
    e.need(doc.get("schema_version") == 1, f"{p}: schema_version must be 1")
    e.need(doc.get("robot_id") == path.parent.name, f"{p}: robot_id must equal the folder name")
    e.need(doc.get("basis") == "estimate" and isinstance(doc.get("reason"), str) and doc["reason"],
           f"{p}: estimated groups need basis: estimate and a reason")
    player = doc.get("player") or {}
    e.need(all(isinstance(player.get(k), str) and player[k] for k in ("path", "file_format", "source")),
           f"{p}: player needs path, file_format and source")
    pose = next((x["value"] for x in iface.get("parameters") or []
                 if str(x.get("name", "")).endswith("/init_pose") and isinstance(x.get("value"), dict)), {})
    e.need(pose, f"{p}: {iface_path.name} records no init_pose parameter the offsets apply to")
    urdf = ET.parse(path.parent / iface["model"]["urdf"]).getroot()
    limits = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
              for j in urdf.iter("joint") if j.find("limit") is not None}
    dirs = joint_directions(iface)
    # the servo map (optional): joint -> [servo id, init pulse, sign]; targets stay in 0-1000
    servos = doc.get("servos")
    if servos is not None:
        ok = isinstance(servos, dict) and all(
            isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
            and 0 <= v[1] <= 1000 and v[2] in (1, -1) for v in servos.values())
        if e.need(ok, f"{p}: servos must map each joint to [servo id, init pulse 0-1000, sign +-1]"):
            ids = [v[0] for v in servos.values()]
            e.need(len(set(ids)) == len(ids), f"{p}: servos: servo ids repeat")
            e.need(set(servos) == set(pose), f"{p}: servos must map exactly the init-pose joints")
        else:
            servos = None
    pinned = [f"{s['url']}/blob/{s['revision']}/" for s in iface.get("sources") or []
              if s.get("url") and s.get("revision")]
    groups = doc.get("groups")
    e.need(isinstance(groups, dict) and groups, f"{p}: groups missing")
    for name, g in (groups or {}).items():
        w = f"{p}: groups.{name}"
        e.need(isinstance(g.get("description"), str) and g["description"], f"{w}.description missing")
        if "vendor_source" in g:
            urls = g["vendor_source"] if isinstance(g["vendor_source"], list) else [g["vendor_source"]]
            e.need(urls and all(isinstance(u, str) and any(u.startswith(b) for b in pinned) and "#L" in u
                                for u in urls),
                   f"{w}.vendor_source must be pinned line URLs of a recorded source")
        frames = g.get("frames")
        e.need(isinstance(frames, list) and frames, f"{w}.frames missing")
        for i, f in enumerate(frames or []):
            e.need(isinstance(f, dict) and set(f) == {"time_ms", "offsets_rad"}
                   and isinstance(f.get("time_ms"), int) and f["time_ms"] > 0
                   and isinstance(f.get("offsets_rad"), dict), f"{w}.frames[{i}] must be {{time_ms > 0, offsets_rad}}")
            for joint, off in ((f or {}).get("offsets_rad") or {}).items():
                if not e.need(joint in pose and joint in limits and _is_num(off),
                              f"{w}.frames[{i}]: {joint} is not a recorded init-pose joint with a URDF limit"):
                    continue
                lo, hi = limits[joint]
                urdf_target = dirs.get(joint, 1) * (pose[joint] + off)
                e.need(lo <= urdf_target <= hi,
                       f"{w}.frames[{i}]: {joint} target {pose[joint] + off:.3f} (URDF {urdf_target:.3f}) "
                       f"outside the URDF limit [{lo}, {hi}]")
                if servos and joint in servos:
                    _, init, sign = servos[joint]
                    pulse = init + (pose[joint] + off) * sign * 1000 / math.radians(240)
                    e.need(-0.5 <= pulse <= 1000.5,
                           f"{w}.frames[{i}]: {joint} target {pose[joint] + off:.3f} is pulse {pulse:.0f}, "
                           f"outside the servo pulse range 0-1000")
        last = (frames or [{}])[-1]
        e.need(isinstance(last, dict) and not any((last.get("offsets_rad") or {}).values()),
               f"{w}: the last frame must be the init pose (offsets_rad: {{}})")
    e.need(doc.get("smoke_example") in (groups or {}), f"{p}: smoke_example is not one of the groups")
    motion = next((m for m in iface.get("motions") or [] if m.get("id") == "action_group"), {})
    cmd = motion.get("command") or {}
    e.need(cmd.get("estimated_groups") == path.name, f"{p}: motions[action_group].command.estimated_groups must name it")
    e.need((cmd.get("smoke_example") or {}).get("data") == doc.get("smoke_example")
           and cmd.get("smoke_example_basis") == "estimate",
           f"{p}: motions[action_group].command.smoke_example must be the estimated smoke_example")
    return list(e)


if __name__ == "__main__":
    bad = 0
    for arg in sys.argv[1:]:
        errs = validate_action_groups(arg) if Path(arg).name == "action_groups.yml" else validate(arg)
        for msg in errs:
            print(msg)
        bad += bool(errs)
        print(f"{arg}: {'OK' if not errs else f'{len(errs)} error(s)'}")
    sys.exit(1 if bad else 0)
