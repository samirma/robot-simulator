"""Generate robots_specs/ainex/model.xml from robots_specs/ainex/ainex.urdf (derived model).

    python3 robots_specs/tools/models/ainex.py      # writes robots_specs/ainex/model.xml

Rules (import.md, "Conversion steps"): every URDF link a body at its joint origin, every
revolute joint a hinge with the URDF axis, limits and dynamics, every visual mesh a visual geom and
every collision mesh a collision geom at its URDF origin, every URDF inertial as
`fullinertia`. Added (documented adaptations): freejoint on base_link, sole boxes under
each foot, the hands' collision in pieces and their stops, position actuators, the head camera,
the IMU site and the `home` keyframe.
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _slices import box_directions, cell_points, even_directions, farthest, triangles, \
    vertices  # noqa: E402

R = Path(__file__).resolve().parents[2] / "ainex"
urdf = ET.parse(R / "ainex.urdf").getroot()


def f(v):
    s = f"{float(v):.9g}"
    return "0" if s in ("-0", "0") else s


def fl(vals):
    return " ".join(f(v) for v in vals)


def rpy_quat(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def origin(el):
    o = el.find("origin") if el is not None else None
    xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return xyz, rpy


links = {l.get("name"): l for l in urdf.findall("link")}
joints = urdf.findall("joint")
children = {}
for j in joints:
    children.setdefault(j.find("parent").get("link"), []).append(j)
materials = {m.get("name"): m.find("color").get("rgba") for m in urdf.findall("material")
             if m.find("color") is not None}

# --- servo classes (gains are estimates; import.md "Actuators") ----------------------
# 35 kg.cm class (HX-35H / HX-35HM): docs 5.1.4.1 put 10 HX-35H in the lower limbs, 2 HX-35HM at
# the torso-leg connection and 4 HX-35H in the torso and arms -> the 12 leg joints and the 4
# shoulder joints (the shoulders: an estimate). 12 kg.cm class (HX-12H): no count in the docs;
# the other 8 joints (elbows, grippers, head), derived from the 24 servos of docs 1.2.1.4 (docs
# 5.1.4.1's "20" conflicts; import.md figures table). A class's force range is its servos'
# documented stall torque, below the URDF effort limit that every hinge keeps (import.md,
# adaptation 8): the model does not exceed the documented servos.
LEG = {"hip_yaw", "hip_roll", "hip_pitch", "knee", "ank_pitch", "ank_roll"}
KGF_CM = 0.0980665                                   # N m per kg.cm
STALL = {"servo35": 35 * KGF_CM, "servo12": 12 * KGF_CM}
def servo_class(jname):
    base = jname[2:] if jname[:2] in ("l_", "r_") else jname
    if base in LEG or base in ("sho_pitch", "sho_roll"):
        return "servo35"
    return "servo12"

# --- boot init pose (ainex_kinematics/config/init_pose.yaml), the controller's angles --
INIT = {"l_ank_pitch": 0.625, "l_ank_roll": 0.016, "l_hip_pitch": -0.828, "l_hip_roll": 0.016,
        "l_hip_yaw": 0.0, "l_knee": 1.192, "l_sho_pitch": 0.0, "l_sho_roll": 1.293,
        "l_el_pitch": -0.10, "l_el_yaw": -1.926, "l_gripper": 0.0,
        "r_ank_pitch": -0.625, "r_ank_roll": -0.016, "r_hip_pitch": 0.828, "r_hip_roll": -0.016,
        "r_hip_yaw": 0.0, "r_knee": -1.192, "r_sho_pitch": 0.0, "r_sho_roll": -1.293,
        "r_el_pitch": 0.10, "r_el_yaw": 1.926, "r_gripper": 0.0, "head_pan": 0.0, "head_tilt": 0.0}
# URDF angle = direction x controller angle: the record's model.joint_directions (ros.yml)
DIR = {j: int(r["direction"])
       for r in yaml.safe_load((R / "ros.yml").read_text())["model"]["joint_directions"]
       for j in r["joints"]}

# Foot sole: ank_roll_link mesh AABB (meshes/?_ank_roll_link.STL, link frame):
#   x [-0.0379, 0.0972], y r:[-0.052, 0.0241] l:[-0.024, 0.052], z min -0.0231
SOLE = {"r_ank_roll_link": (0.02965, -0.01395), "l_ank_roll_link": (0.02965, 0.0140)}
SOLE_HALF = (0.06755, 0.038, 0.002)
SOLE_Z = -0.0231 + 0.002

# The hands (import.md, adaptation 9): cells of the two meshes of the right hand, each a convex
# piece of its own, {piece: {axis: (low, high)}} in the link frame, m. The left hand's meshes are
# the right's mirrored in y.
OPEN_END = 1.0                                         # beyond the mesh on that side
HAND = {
    "el_yaw_link": {
        "wrist": {1: (-0.034, OPEN_END)},
        "servo": {0: (-0.016, 0.016), 1: (-0.0985, -0.034), 2: (-OPEN_END, -0.0037)},
        "palm": {1: (-0.1223, -0.034), 2: (-0.0037, OPEN_END)},
        "side_a": {0: (-OPEN_END, -0.017), 1: (-0.077, -0.034), 2: (-OPEN_END, -0.002)},
        "side_b": {0: (0.017, OPEN_END), 1: (-0.077, -0.034), 2: (-OPEN_END, -0.002)},
        "rim_a": {0: (-OPEN_END, -0.017), 1: (-0.0925, -0.077), 2: (-OPEN_END, -0.002)},
        "rim_b": {0: (0.017, OPEN_END), 1: (-0.0925, -0.077), 2: (-OPEN_END, -0.002)},
        "lip_a": {0: (-OPEN_END, -0.017), 1: (-0.1223, -0.0925), 2: (-OPEN_END, -0.002)},
        "lip_b": {0: (0.017, OPEN_END), 1: (-0.1223, -0.0925), 2: (-OPEN_END, -0.002)},
        "knuckle": {1: (-0.1272, -0.1223)},
        "finger_a": {0: (-OPEN_END, 0), 1: (-OPEN_END, -0.1272)},
        "finger_b": {0: (0, OPEN_END), 1: (-OPEN_END, -0.1272)},
    },
    "gripper_link": {
        "hub_a": {0: (-OPEN_END, -0.02), 1: (-0.0105, OPEN_END)},
        "hub_b": {0: (-0.02, OPEN_END), 1: (-0.0105, OPEN_END)},
        "side_a": {0: (-OPEN_END, -0.038), 1: (-0.0305, -0.0105)},
        "side_b": {0: (-0.0003, OPEN_END), 1: (-0.0305, -0.0105)},
        "palm": {1: (-0.0305, -0.0105), 2: (-OPEN_END, -0.0143)},
        "finger": {1: (-OPEN_END, -0.0305)},
    },
}
# the gripper joint's angles, right hand, at which the moving finger's side plate meets the fixed
# one's lip (closed) and the forearm's side (open) (rad)
HAND_STOPS = (-0.61, 1.44)
HAND_DIRECTIONS = even_directions(100) + box_directions()

# Camera: frame "camera" (usb_cam camera_frame_id). URDF camera_link sits on body_link at
# xyz (0.0430140359, 0, 0.1523561209); the camera is in the head, so it is mounted on
# head_tilt_link at the pose that coincides with camera_link when head_pan = head_tilt = 0.
HP = (-0.00410029363273529, 0.0, 0.107800000000251)       # head_pan origin in body_link
HT = (0.00904594549071587, -0.0185733521405788, 0.0281579437975029)  # head_tilt in head_pan
CAM = (0.0430140359009206, 0.0, 0.152356120938238)
CAM_IN_TILT = tuple(CAM[i] - HP[i] - HT[i] for i in range(3))
FY, H = 270.0, 480
FOVY = 2 * math.degrees(math.atan((H / 2) / FY))

mj = ET.Element("mujoco", model="ainex")
ET.SubElement(mj, "compiler", angle="radian", meshdir=".", autolimits="true")
default = ET.SubElement(mj, "default")
dcls = ET.SubElement(default, "default", {"class": "ainex"})
# armature: an estimate (the URDF has none; import.md figures table); damping and frictionloss
# are each hinge's URDF <dynamics>
ET.SubElement(dcls, "joint", armature="0.005")
vis = ET.SubElement(dcls, "default", {"class": "visual"})
ET.SubElement(vis, "geom", type="mesh", contype="0", conaffinity="0", group="2")
col = ET.SubElement(dcls, "default", {"class": "collision"})
# contact figures are estimates (import.md, Estimates, "Contact figures of the model"): MuJoCo's
# default friction here; the sole's sliding 1.5 is the vendor's Gazebo foot value
ET.SubElement(col, "geom", group="3", condim="3", friction="1.0 0.005 0.0001")
# a hand's contact resists turning and is stiff against its servo's force (adaptation 9)
hand = ET.SubElement(col, "default", {"class": "hand"})
ET.SubElement(hand, "geom", type="mesh", condim="4", solref="0.004 1",
              solimp="0.99 0.999 0.001", priority="1")
sole = ET.SubElement(dcls, "default", {"class": "sole"})
ET.SubElement(sole, "geom", type="box", group="3", condim="4", friction="1.5 0.02 0.0001",
              priority="1", solref="0.004 1")
EFFORTS = {float(j.find("limit").get("effort")) for j in joints if j.get("type") == "revolute"}
assert len(EFFORTS) == 1, EFFORTS      # the URDF gives every joint the same effort (6 N m)
assert max(STALL.values()) < min(EFFORTS), EFFORTS     # the servos stall below it
for name, kp in (("servo35", 30), ("servo12", 10)):
    c = ET.SubElement(dcls, "default", {"class": name})
    ET.SubElement(c, "position", kp=str(kp), dampratio="1", forcerange=fl((-STALL[name], STALL[name])))

asset = ET.SubElement(mj, "asset")
for lname, l in links.items():
    v = l.find("visual/geometry/mesh")
    if v is not None:
        fn = v.get("filename").replace("package://ainex_description/", "")
        ET.SubElement(asset, "mesh", name=lname, file=fn)
for mname, rgba in materials.items():
    ET.SubElement(asset, "material", name=mname, rgba=rgba)

world = ET.SubElement(mj, "worldbody")
HOME_Z = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2029
HOME_PITCH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2609658522284916   # soles flat: torso leans forward
root = ET.SubElement(world, "body", name="base_link", childclass="ainex", pos=fl((0, 0, HOME_Z)),
                     quat=fl((math.cos(HOME_PITCH / 2), 0, math.sin(HOME_PITCH / 2), 0)))
ET.SubElement(root, "freejoint", name="root")
order = []


def hand_pieces(lname, body):
    """The collision of a hand's link: the pieces of HAND, in place of its mesh's hull."""
    mirror = -1 if lname.startswith("l_") else 1
    tris = triangles(R / "meshes" / f"{lname}.STL")
    for piece, cell in HAND[lname[2:]].items():
        cell = {a: tuple(sorted(mirror * v for v in span)) if a == 1 else span
                for a, span in cell.items()}
        name = f"{lname}_{piece}"
        ET.SubElement(asset, "mesh", name=name,
                      vertex=vertices(farthest(cell_points(tris, cell), HAND_DIRECTIONS)))
        ET.SubElement(body, "geom", {"class": "hand", "name": name, "mesh": name})


def emit(lname, body):
    l = links[lname]
    inertial = l.find("inertial")
    if inertial is not None:
        xyz, rpy = origin(inertial)
        i = inertial.find("inertia").attrib
        attrs = {"pos": fl(xyz), "mass": f(inertial.find("mass").get("value")),
                 "fullinertia": fl([i["ixx"], i["iyy"], i["izz"], i["ixy"], i["ixz"], i["iyz"]])}
        if any(rpy):
            attrs["quat"] = fl(rpy_quat(*rpy))
        ET.SubElement(body, "inertial", attrs)
    for kind in ("visual", "collision"):
        if kind == "collision" and lname[2:] in HAND:
            hand_pieces(lname, body)
            continue
        for part in l.findall(kind):
            m = part.find("geometry/mesh")
            if m is None:
                continue
            xyz, rpy = origin(part)
            a = {"class": kind, "type": "mesh", "mesh": lname}
            if any(xyz):
                a["pos"] = fl(xyz)
            if any(rpy):
                a["quat"] = fl(rpy_quat(*rpy))
            if kind == "visual":
                mat = part.find("material")
                if mat is not None and mat.get("name") in materials:
                    a["material"] = mat.get("name")
            else:
                a["name"] = f"{lname}_collision"
            ET.SubElement(body, "geom", a)
    if lname in SOLE:
        cx, cy = SOLE[lname]
        ET.SubElement(body, "geom", {"name": f"{lname[:2]}sole", "class": "sole",
                                     "pos": fl((cx, cy, SOLE_Z)), "size": fl(SOLE_HALF)})
    if lname == "head_tilt_link":
        ET.SubElement(body, "camera", name="camera", pos=fl(CAM_IN_TILT),
                      xyaxes="0 -1 0 0 0 1", fovy=f(FOVY), resolution="640 480")
    if lname == "imu_link":
        ET.SubElement(body, "site", name="imu_link", size="0.005", group="4")
    for j in children.get(lname, []):
        child = j.find("child").get("link")
        xyz, rpy = origin(j)
        a = {"name": child}
        if any(xyz):
            a["pos"] = fl(xyz)
        if any(rpy):
            a["quat"] = fl(rpy_quat(*rpy))
        sub = ET.SubElement(body, "body", a)
        if j.get("type") in ("revolute", "continuous"):
            lim = j.find("limit")
            ja = {"name": j.get("name"), "axis": fl(float(v) for v in j.find("axis").get("xyz").split())}
            if j.get("type") == "revolute":
                ja["range"] = fl((lim.get("lower"), lim.get("upper")))
            if lim is not None and lim.get("effort"):
                # the URDF effort limit (6 N m); the actuator's forcerange is its servo's lower
                # stall torque (import.md, adaptation 8)
                ja["actuatorfrcrange"] = fl((-float(lim.get("effort")), float(lim.get("effort"))))
            dyn = j.find("dynamics")
            if dyn is not None:
                # the URDF's joint dynamics: viscous damping, and Coulomb friction as frictionloss
                ja["damping"] = f(dyn.get("damping", 0))
                ja["frictionloss"] = f(dyn.get("friction", 0))
            ET.SubElement(sub, "joint", ja)
            order.append((j.get("name"), ja.get("range")))
        emit(child, sub)


emit("base_link", root)

contact = ET.SubElement(mj, "contact")
# convex hulls of these non-adjacent links overlap in the URDF meshes themselves (import.md)
for a, b in (("r_hip_yaw_link", "r_hip_pitch_link"), ("l_hip_yaw_link", "l_hip_pitch_link"),
             ("r_knee_link", "r_ank_roll_link"), ("l_knee_link", "l_ank_roll_link")):
    ET.SubElement(contact, "exclude", body1=a, body2=b)

# MuJoCo lets the two links of a joint pass through each other: a limit at the angles where they
# meet stops the hands, and leaves the joint the URDF's range
tendon = ET.SubElement(mj, "tendon")
for side, stops in (("r", HAND_STOPS), ("l", [-a for a in reversed(HAND_STOPS)])):
    stop = ET.SubElement(tendon, "fixed", name=f"{side}_hand_stops", range=fl(stops),
                         solreflimit="0.004 1")
    ET.SubElement(stop, "joint", joint=f"{side}_gripper", coef="1")

act = ET.SubElement(mj, "actuator")
for jn, rng in order:
    ET.SubElement(act, "position", {"name": jn, "joint": jn, "class": servo_class(jn),
                                     "ctrlrange": rng})

sensor = ET.SubElement(mj, "sensor")
ET.SubElement(sensor, "accelerometer", name="imu_accel", site="imu_link")
ET.SubElement(sensor, "gyro", name="imu_gyro", site="imu_link")
ET.SubElement(sensor, "magnetometer", name="imu_mag", site="imu_link")

# home keyframe: root height from the standing check (import.md), joints = the boot's init pose
# on the URDF axes
kf = ET.SubElement(mj, "keyframe")
HOME = {jn: DIR[jn] * INIT[jn] for jn in INIT}
qpos = [0, 0, HOME_Z, math.cos(HOME_PITCH / 2), 0, math.sin(HOME_PITCH / 2), 0] + [HOME[jn] for jn, _ in order]
ET.SubElement(kf, "key", name="home", qpos=fl(qpos), ctrl=fl(HOME[jn] for jn, _ in order))

ET.indent(mj, "  ")
body = ET.tostring(mj, encoding="unicode")
header = """<!--
  DERIVED MuJoCo model of the Hiwonder AiNex - NOT manufacturer-provided.
  Converted from robots_specs/ainex/ainex.urdf (expansion of the official xacro in
  https://github.com/Hiwonder/ainex @ e8fe2a816797cf83054135160df5a82ec3596a69).
  Adaptations and estimates (freejoint, foot soles, the hands' collision and stops, servo
  actuators, head camera, IMU site, home keyframe) are listed in import.md. Meshes: robots_specs/tools/fetch_meshes.py.
-->
"""
(R / "model.xml").write_text(header + body + "\n")
print("wrote", R / "model.xml", "fovy", FOVY, "cam_in_tilt", CAM_IN_TILT, "joints", len(order))
