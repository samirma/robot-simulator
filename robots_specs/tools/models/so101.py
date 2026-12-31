"""Derive robots_specs/so101/model.xml from the official so101_new_calib.xml.

Kinematics (joint origins, names, limits) follow the boot robot_description
(robots_specs/so101/boot/robot_description.urdf); everything else is copied from the official MJCF.
"""
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

F = Path(__file__).resolve().parents[2] / "so101"
OFFICIAL = F / "so101_new_calib.xml"
BOOT = F / "boot" / "robot_description.urdf"
OUT = F / "model.xml"

BODY = {"base": "base_link", "shoulder": "shoulder_link", "upper_arm": "upper_arm_link",
        "lower_arm": "lower_arm_link", "wrist": "wrist_link", "gripper": "gripper_link",
        "moving_jaw_so101_v1": "jaw_link"}
JOINT = {"shoulder_pan": "shoulder_pan_joint", "shoulder_lift": "shoulder_lift_joint",
         "elbow_flex": "elbow_flex_joint", "wrist_flex": "wrist_flex_joint",
         "wrist_roll": "wrist_roll_joint", "gripper": "gripper_joint"}


# The two fingers' collision: slices of the official meshes along the finger, each its own convex
# hull (import.md, adaptation A1). The cuts are where the stepped finger pads step.
# {body: (mesh, axis of the slices in the body frame, cuts in m)}
FINGER_SLICES = {
    "gripper_link": ("wrist_roll_follower_so101_v1", 2, (-0.1045, -0.09443, -0.08443, -0.06477, -0.04512, -0.0375, 0.0011)),
    "jaw_link": ("moving_jaw_so101_v1", 1, (-0.0821, -0.072, -0.062, -0.022, 0.0101)),
}
FINGER_DIRECTIONS = 160       # a slice keeps its farthest mesh point in each of these directions


def fmt(vals):
    out = []
    for v in vals:
        s = f"{float(v):.9g}"
        out.append("0" if s in ("-0", "0") else s)
    return " ".join(out)


def urdf_joints():
    root = ET.parse(BOOT).getroot()
    j = {}
    for e in root.findall("joint"):
        o = e.find("origin")
        lim = e.find("limit")
        j[e.get("name")] = {
            "xyz": [float(v) for v in o.get("xyz").split()],
            "rpy": [float(v) for v in o.get("rpy").split()],
            "limit": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None,
            "effort": float(lim.get("effort")) if lim is not None else None,
            "child": e.find("child").get("link"),
        }
    return j


def quat_wxyz(rpy):
    x, y, z, w = Rot.from_euler("xyz", rpy).as_quat()
    return [w, x, y, z]


def slice_points(stem, pos, quat, axis, lo, hi):
    """The points spanning the hull of a mesh between two planes across an axis of its body."""
    data = (F / "assets" / f"{stem}.stl").read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    tri = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("c", "<u2")]), n,
                        84)["v"].astype(float)
    w, x, y, z = quat
    tri = Rot.from_quat([x, y, z, w]).apply(tri.reshape(-1, 3)).reshape(-1, 3, 3) + pos
    a, b = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
    points = [a[(a[:, axis] >= lo) & (a[:, axis] <= hi)]]
    for cut in (lo, hi):
        across = (a[:, axis] - cut) * (b[:, axis] - cut) < 0
        p, q = a[across], b[across]
        points.append(p + ((cut - p[:, axis]) / (q[:, axis] - p[:, axis]))[:, None] * (q - p))
    points = np.unique(np.round(np.vstack(points), 5), axis=0)
    i = np.arange(FINGER_DIRECTIONS)
    h = 1 - (2 * i + 1) / FINGER_DIRECTIONS
    r, turn = np.sqrt(1 - h * h), i * math.pi * (3 - math.sqrt(5))
    d = np.column_stack([r * np.cos(turn), r * np.sin(turn), h])
    # and the corners of the slice
    d = np.vstack([d, [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                   *([[s if k == j else e for k in range(3)] for s in (-1, 1)]
                     for j in range(3) for e in (-0.05, 0.05))])
    return points[np.unique(np.argmax(points @ d.T, axis=0))]


def finger_slices(root):
    """Replace the fingers' whole-mesh collision, whose hulls fill the space between them."""
    for body in root.iter("body"):
        if body.get("name") not in FINGER_SLICES:
            continue
        stem, axis, cuts = FINGER_SLICES[body.get("name")]
        geom = next(g for g in body.findall("geom")
                    if g.get("class") == "collision" and g.get("mesh") == stem)
        at = list(body).index(geom)
        body.remove(geom)
        pos, quat = ([float(v) for v in geom.get(k).split()] for k in ("pos", "quat"))
        for k, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            lo += 3e-5            # not the face of the step itself, which the next pad ends in
            name = f"{body.get('name')}_slice{k}"
            ET.SubElement(root.find("asset"), "mesh", name=name, vertex="  ".join(
                " ".join(f"{c:.5f}" for c in p)
                for p in slice_points(stem, pos, quat, axis, lo, hi)))
            body.insert(at + k, ET.Element("geom", {"class": "finger", "name": name,
                                                    "mesh": name}))


def main():
    uj = urdf_joints()
    tree = ET.parse(OFFICIAL)
    root = tree.getroot()
    root.set("model", "so101")
    comp = root.find("compiler")
    comp.set("meshdir", ".")
    for m in root.find("asset").findall("mesh"):
        f = m.get("file")
        m.set("name", Path(f).stem)
        m.set("file", f"assets/{f}")
    # bodies and joints
    for body in root.iter("body"):
        old = body.get("name")
        body.set("name", BODY[old])
        j = body.find("joint")
        if j is not None:
            new = JOINT[j.get("name")]
            j.set("name", new)
            u = uj[new]
            body.set("pos", fmt(u["xyz"]))
            body.set("quat", fmt(quat_wxyz(u["rpy"])))
            j.set("range", fmt(u["limit"]))
            j.set("actuatorfrcrange", fmt([-u["effort"], u["effort"]]))
    for a in root.find("actuator"):
        new = JOINT[a.get("joint")]
        a.set("name", new)
        a.set("joint", new)
        a.set("ctrlrange", fmt(uj[new]["limit"]))
    finger_slices(root)
    for d in root.iter("default"):
        if d.get("class") == "collision":
            # contact stiff against the servo's force: MuJoCo's own lets a gripped part of a few
            # grams sink millimetres into the fingers (import.md, adaptation A1)
            finger = ET.SubElement(d, "default", {"class": "finger"})
            ET.SubElement(finger, "geom", type="mesh", condim="4", friction="1 0.005 0.0001",
                          solref="0.004 1", solimp="0.95 0.99 0.001", priority="1")
            break
    # gripper_frame_link as a site at the boot's fixed-joint pose; wrist camera
    gl = next(b for b in root.iter("body") if b.get("name") == "gripper_link")
    gf = uj["gripper_frame_joint"]
    site = ET.Element("site", {"name": "gripper_frame_link", "group": "3", "size": "0.004",
                               "pos": fmt(gf["xyz"]), "quat": fmt(quat_wxyz(gf["rpy"]))})
    idx = list(gl).index(next(e for e in gl if e.tag == "site")) + 1
    gl.insert(idx, site)
    # Estimated mount (import.md): lens on the hex-nut mount plate on the +y side of gripper_link,
    # centred over the jaw gap, looking along the fingers (-z) pitched 15 deg toward them.
    tilt = math.radians(15.0)
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])       # MuJoCo camera +y
    hfov = math.radians(70.0)
    fovy = 2 * math.degrees(math.atan(math.tan(hfov / 2) * 480 / 640))
    cam = ET.Element("camera", {"name": "default_cam", "mode": "fixed",
                                "pos": fmt([-0.008, 0.045, -0.01]),
                                "xyaxes": fmt(list(right) + list(up)),
                                "fovy": f"{fovy:.4f}", "resolution": "640 480"})
    gl.insert(idx + 1, cam)
    # keyframe: the pose it spawns in, a natural ready pose (shoulder lift -0.6, elbow 1.2:
    # upper arm back, forearm forward, gripper angled down) instead of the boot's
    # initial_position 0.0 on every joint, which holds the arm stretched out awkwardly
    ready = [0, -0.6, 1.2, 0, 0, 0]
    kf = ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", {"name": "home", "qpos": fmt(ready), "ctrl": fmt(ready)})

    ET.indent(tree, space="  ")
    body = ET.tostring(root, encoding="unicode")
    # the official file's comments are dropped by ElementTree; re-add provenance at the top
    header = f"""<?xml version="1.0" ?>
<!--
  DERIVED MODEL - not manufacturer-provided. See robots_specs/so101/import.md.

  Derived from the official TheRobotStudio MJCF so101_new_calib.xml (SO-ARM100 @
  aec17bbc256d1a7342d53aaa4950595d4c30b40d, Simulation/SO101), which is kept unmodified next to
  this file. Geometry, meshes (assets/), materials, inertials, joint dynamics classes and actuator
  gains are the official file's. Changes, each an adaptation listed in import.md:
    * body, joint and actuator names, joint origins (zero offsets) and joint ranges follow the
      authoritative boot's robot_description (ros2_so_arm @ e166df9, boot/robot_description.urdf);
    * the boot's joint effort limit as each joint's actuatorfrcrange;
    * the two fingers collide as slices of their meshes with a stiff contact (class finger): the
      hull of a whole finger mesh fills the space between the fingers (adaptation A1);
    * site gripper_frame_link at the boot's gripper_frame_joint pose;
    * camera default_cam: the usb_cam wrist camera (frame_id default_cam), 640x480, at an
      ESTIMATED mount pose and ESTIMATED field of view (the boot publishes no calibration);
    * keyframe home: the spawn pose, a natural ready pose (shoulder lift -0.6, elbow 1.2, the
      rest 0.0) rather than the boot's initial_position 0.0 on every joint.
  Generated by the conversion steps in import.md.
-->
"""
    OUT.write_text(header + body + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
