"""The profiles' `model` sections behind the page's 3D model (console spec §2.2): traced to the
pinned vendor sources and bound to the catalog fields that command each joint with the
documented unit mapping (independence from the simulator: test_independence.py)."""

import dataclasses
import math
import re

import pytest

from robot_console.profiles import SUPPORTED_IDS, all_profiles_json, load, load_all
from test_profiles import AINEX_SERVOS, TICKS_PER_RAD, angle2pulse

TRACE = re.compile(r"^(?P<key>[A-Za-z0-9_.-]+):(?P<path>[^#\s]+)#L\d+")

# Every catalog field that commands a joint, and the names of the joints in the vendor URDF it
# commands; listed here independently of the profiles' model sections.
COMMANDED = {
    "rebot_b601_rs": {**{("arm_trajectory", f"joint{i}"): {f"joint{i}"} for i in range(1, 7)},
                      # the one gripper motor drives both prismatic fingers
                      ("gripper", "position"): {"gripper_joint1", "gripper_joint2"}},
    # every AiNex servo: its control (named as the joint) commands the joint, in the joint's rad
    "ainex": {(j, "position"): {j} for j in (
        "head_pan", "head_tilt", "l_sho_pitch", "l_sho_roll", "l_el_pitch", "l_el_yaw", "l_gripper", "r_sho_pitch",
        "r_sho_roll", "r_el_pitch", "r_el_yaw", "r_gripper", "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee",
        "l_ank_pitch", "l_ank_roll", "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll")},
    "rosmaster_x3_plus": {**{("arm_pose", f"j{i}"): {f"arm_joint{i}"} for i in range(1, 6)},
                          ("arm_pose", "gripper"): {"grip_joint"}, ("gripper", "angle"): {"grip_joint"}},
    "myagv": {},
    "so101": {**{("arm_trajectory", n): {f"{n}_joint"} for n in (
        "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")},
              ("gripper", "position"): {"gripper_joint"}},
}


def bindings(pid):
    """(control, field, joint row, binding) of every command binding of the profile's model."""
    m = load(pid).raw["model"]
    return [(b["control"], b["field"], j, b) for j in m["joints"] for b in j.get("command") or []]


def field(pid, cid, name):
    c = next(c for c in load(pid).controls if c.id == cid)
    return next(f for f in c.fields if f.name == name)


@pytest.mark.parametrize("pid", SUPPORTED_IDS)
def test_every_commanding_field_is_bound_to_its_joint(pid):
    got = {}
    for cid, name, j, _ in bindings(pid):
        got.setdefault((cid, name), set()).add(j["name"])
    assert got == COMMANDED[pid]
    for cid, name, j, b in bindings(pid):
        assert field(pid, cid, name).choices is None and not j.get("mimic"), j["name"]
        # a revolute joint turns by the field (in its rad, or through a documented mapping); a
        # prismatic joint slides in m, so only a documented mapping can bind a field to it
        assert j["type"] in ("revolute", "prismatic"), j["name"]
        if j["type"] == "prismatic":
            assert "scale" in b or "offset" in b, j["name"]


@pytest.mark.parametrize("pid", SUPPORTED_IDS)
def test_model_rows_trace_to_pinned_sources_and_form_one_tree(pid):
    p = load(pid)
    m = p.raw["model"]
    rows = (m["joints"] + (m.get("tips") or []) + (m.get("boxes") or []) + ([m["feedback"]] if m["feedback"] else [])
            + [b for j in m["joints"] for b in j.get("command") or [] if "scale" in b or "offset" in b])
    for r in rows:
        t = TRACE.match(str(r.get("source", "")))
        assert t and t["key"] in p.sources, r
    children = [j["child"] for j in m["joints"]]
    assert len(children) == len(set(children)) and m["root"] not in children
    links = {m["root"], *children}
    for j in m["joints"]:
        assert j["parent"] in links
        assert len(j["xyz"]) == 3 and len(j["rpy"]) == 3
        if j["type"] != "fixed":
            assert len(j["axis"]) == 3 and math.hypot(*j["axis"]) > 0
        if j.get("mimic"):
            assert j["mimic"]["joint"] in {x["name"] for x in m["joints"]}
    for t in m.get("tips") or []:
        assert t["link"] in links
    for b in m.get("boxes") or []:
        assert b["link"] in links and all(lo <= hi for lo, hi in zip(b["min"], b["max"]))


@pytest.mark.parametrize("pid", SUPPORTED_IDS)
def test_feedback_is_a_documented_joint_state_output(pid):
    p = load(pid)
    fb = p.raw["model"]["feedback"]
    reported = [j for j in p.raw["model"]["joints"] if j.get("reported")]
    if fb is None:
        assert not reported
        return
    e = p.endpoint(fb["topic"])
    assert e is not None and e.kind == "topic" and e.direction == "out" and not e.optional
    assert e.type == fb["type"] and e.type.replace("/msg/", "/") == "sensor_msgs/JointState"
    assert reported
    # the page subscribes to nothing but the target's cameras and its profile's sensors (console spec §2.2)
    assert fb["topic"] in {s.topic for s in p.sensors}


@pytest.mark.parametrize("pid", SUPPORTED_IDS)
def test_unit_mappings_keep_field_limits_within_the_joint_limits(pid):
    for cid, name, j, b in bindings(pid):
        f = field(pid, cid, name)
        scale, offset = float(b.get("scale", 1)), float(b.get("offset", 0))
        lo, hi = sorted((f.min * scale + offset, f.max * scale + offset))
        # 0.04 rad: the ROSMASTER driver maps its 30 deg gripper end to -pi/2 where the URDF stops at
        # -1.54; a prismatic joint (m) stays within its limits up to rounding
        tol = 0.04 if j["type"] == "revolute" else 1e-9
        assert j["min"] - tol <= lo <= hi <= j["max"] + tol, (cid, name, lo, hi, j["min"], j["max"])
        if "scale" not in b and "offset" not in b:
            assert f.unit == "rad"


def test_rosmaster_mapping_is_the_drivers_joint_states_mapping():
    """Mcnamu_X3plus.py joints_states_update: rad = (deg - 90) * pi/180, the gripper's 30..180
    deg first mapped linearly to 0..90."""
    def driver(deg, gripper):
        if gripper:
            deg = (deg - 30) * 90 / 150
        return (deg - 90) * math.pi / 180
    for cid, name, j, b in bindings("rosmaster_x3_plus"):
        f = field("rosmaster_x3_plus", cid, name)
        for deg in (f.min, (f.min + f.max) / 2, f.max):
            got = deg * float(b["scale"]) + float(b["offset"])
            assert got == pytest.approx(driver(deg, j["name"] == "grip_joint"), abs=1e-6), (cid, name, deg)


def test_rebot_finger_mapping_is_the_controllers_joint_states_mapping():
    """The controller publishes each finger's joint_states position as the gripper motor's ratio
    between close 0.0 and open 5.0 (rebotarm_hardware.yaml, model rs), clamped to 0..1, times that
    finger's RS limit 0.05 / 0.0715 m (ros_publishers.py), which are the URDF's finger limits: the
    model's bindings are that mapping, so a fully open gripper draws both fingers at their limits."""
    def driver(motor):
        ratio = max(0.0, min(1.0, (motor - 0.0) / (5.0 - 0.0)))
        return {"gripper_joint1": ratio * 0.05, "gripper_joint2": ratio * 0.0715}
    f = field("rebot_b601_rs", "gripper", "position")
    fingers = [(j, b) for cid, name, j, b in bindings("rebot_b601_rs") if (cid, name) == ("gripper", "position")]
    assert sorted(j["name"] for j, _ in fingers) == ["gripper_joint1", "gripper_joint2"]
    for j, b in fingers:
        assert j["type"] == "prismatic" and j["max"] == driver(f.max)[j["name"]] and j["min"] == driver(f.min)[j["name"]]
        for motor in (f.min, 1.25, 2.5, 4.0, f.max):
            got = motor * float(b["scale"]) + float(b.get("offset", 0))
            assert got == pytest.approx(driver(motor)[j["name"]], abs=1e-12), (j["name"], motor)


def test_ainex_head_pan_left_is_positive_and_the_model_turns_left_with_it():
    """The vendor app's left head poses are pan pulses above 500, positive pans
    (app_node.py#L143-L150): the label says + = left, and the model, whose head_pan turns
    about -Z (a left turn is a negative head_pan, console spec §2.1), draws the pan negated."""
    pan = next(j for j in load("ainex").raw["model"]["joints"] if j["name"] == "head_pan")
    assert pan["axis"] == [0, 0, -1]
    (b,) = pan["command"]
    assert (b["control"], b["field"], float(b["scale"]), float(b.get("offset", 0))) == ("head_pan", "position", -1.0, 0.0)
    assert "app_node.py#L143-L150" in b["source"]
    label = field("ainex", "head_pan", "position").label
    assert "+ = left" in label and "- = left" not in label


def test_ainex_model_feedback_is_the_polled_read_of_every_commanded_field():
    """The AiNex boot publishes no joint states (feedback null); the profile's polled read measures
    the field that commands each movable joint, so the model can follow the robot (console spec
    §2.2). Each joint turns by its servo's angle (ainex_controller.py#L196-L203 sends the gait's
    goal_position unchanged to Gazebo and, as pulses, to the servos), negated only where the joint
    turns the servo's opposite way (AINEX_NEGATED)."""
    p = load("ainex")
    m = p.raw["model"]
    assert m["feedback"] is None
    (r,) = [r for r in p.reads if r.poll_s]
    measured = {(v.control, v.field) for v in r.values}
    movable = [j for j in m["joints"] if j["type"] != "fixed"]
    for j in movable:
        (b,) = j["command"]
        assert (b["control"], b["field"]) in measured and "offset" not in b, j["name"]
        assert float(b.get("scale", 1)) == (-1.0 if j["name"] in AINEX_NEGATED else 1.0), j["name"]
    assert len(movable) == 24


# The AiNex joints the model draws negated: the head pan (the vendor app's left is a positive pan, a
# negative head_pan), both shoulder rolls (the boot hangs the arms at the sides at roll angles whose
# sign the vendor's Gazebo spawn opposes), and the right shoulder and elbow pitch (a mirrored servo
# pair turns by opposite angles, both URDF pitches of the pair about -Y by the same angle).
AINEX_NEGATED = {"head_pan", "l_sho_roll", "r_sho_roll", "r_sho_pitch", "r_el_pitch"}
AINEX_STANDING = {j: v[3] for j, v in AINEX_SERVOS.items()}     # init_pose.yaml, the boot's pose


def ainex_world(rads):
    """The AiNex model's joint origins (m, root frame) with each control's position at `rads` (the
    controller's rad, 0 where absent), as the page draws them: URDF joint semantics, each joint
    turned by its control's value times the binding's scale."""
    def about(axis, q):
        n = math.sqrt(sum(x * x for x in axis))
        x, y, z = (a / n for a in axis)
        c, s, C = math.cos(q), math.sin(q), 1 - math.cos(q)
        return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]

    def mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    m = load("ainex").raw["model"]
    frames, out, todo = {m["root"]: ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0])}, {}, list(m["joints"])
    while todo:
        j = next(j for j in todo if j["parent"] in frames)
        todo.remove(j)
        R, t = frames[j["parent"]]
        assert j["rpy"] == [0, 0, 0]                          # every AiNex joint frame is axis-aligned
        tc = [t[i] + sum(R[i][k] * j["xyz"][k] for k in range(3)) for i in range(3)]
        if j["type"] == "revolute":
            (b,) = j["command"]
            R = mul(R, about(j["axis"], rads.get(b["control"], 0.0) * float(b.get("scale", 1))))
        frames[j["child"]] = (R, tc)
        out[j["name"]] = tc
    return out


def servo_rad(joint, pulse):
    """The controller's angle of a servo pulse (pulse2angle, ainex_controller.py#L324-L326)."""
    _, init, flipped, _ = AINEX_SERVOS[joint]
    return (pulse - init) / (-TICKS_PER_RAD if flipped else TICKS_PER_RAD)


def test_ainex_boot_pose_hangs_the_arms_with_the_forearms_forward():
    """Console spec §2.2: the model shows the robot's pose. The boot stands the AiNex at init_pose.yaml,
    the angles the bus readback returns, with its arms hanging at its sides (docs 1.2.2.2 Start the Robot)
    and the elbows bent forward, as the vendor's Gazebo spawn holds them (spwan_model.launch#L4-L5:
    elbow yaws of the init pose's signs). Drawn at those angles, each elbow is well below its shoulder,
    each hand below the shoulder and in front of the elbow."""
    w = ainex_world(AINEX_STANDING)
    for s in "lr":
        assert w[f"{s}_el_pitch"][2] < w[f"{s}_sho_roll"][2] - 0.05, s
        assert w[f"{s}_gripper"][2] < w[f"{s}_sho_roll"][2], s
        assert w[f"{s}_gripper"][0] > w[f"{s}_el_yaw"][0] + 0.05, s


def test_ainex_mirrored_servo_angles_draw_a_mirrored_robot():
    """Each left/right servo pair is mirrored: the init pose, a symmetric stance, puts every pair at
    pulses summing to 1000, and the two servos of a pair share their direction, so a mirrored motion is
    opposite controller angles. Drawn at opposite angles, the left side is the right side's mirror
    image (y negated) at every joint, arms and legs alike."""
    pairs = [j[2:] for j in AINEX_SERVOS if j.startswith("l_")]
    assert len(pairs) == 11
    for j in pairs:
        assert AINEX_SERVOS["l_" + j][2] == AINEX_SERVOS["r_" + j][2], j
        assert angle2pulse("l_" + j, AINEX_STANDING["l_" + j]) + angle2pulse("r_" + j, AINEX_STANDING["r_" + j]) == 1000, j
    for k in range(4):
        rads = {}
        for i, j in enumerate(pairs):
            rads["l_" + j] = math.sin(3.7 * k + 1.3 * i)       # spread over -1..1 rad
            rads["r_" + j] = -rads["l_" + j]
        w = ainex_world(rads)
        for n in (n for n in w if n.startswith("l_")):
            x, y, z = w["r_" + n[2:]]
            # 20 um: the vendor's left and right joint origins differ by a few um (CAD export)
            assert w[n] == pytest.approx([x, -y, z], abs=2e-5), (k, n)


def test_ainex_beckoning_swings_the_right_arm_forward():
    """The docs' beckoning (5.1.3.1 Action Editing, steps 4 and 6) lifts the right arm of the standing
    robot with servo 14 at pulse 500, then waves it with servo 20. Drawn, the right elbow comes in front
    of its shoulder, to about its height, while the left arm stays down; servo 13 at the mirrored pulse
    500 brings the left elbow forward the same way."""
    down = ainex_world(AINEX_STANDING)
    w = ainex_world(dict(AINEX_STANDING, r_sho_pitch=servo_rad("r_sho_pitch", 500)))
    assert w["r_el_pitch"][0] > w["r_sho_roll"][0] + 0.05 and abs(w["r_el_pitch"][2] - w["r_sho_roll"][2]) < 0.03
    assert w["l_el_pitch"] == pytest.approx(down["l_el_pitch"], abs=1e-12)
    w = ainex_world(dict(AINEX_STANDING, l_sho_pitch=servo_rad("l_sho_pitch", 500)))
    assert w["l_el_pitch"][0] > w["l_sho_roll"][0] + 0.05 and abs(w["l_el_pitch"][2] - w["l_sho_roll"][2]) < 0.03


def test_the_page_receives_every_model():
    j = all_profiles_json()
    assert [p["id"] for p in j["profiles"]] == list(SUPPORTED_IDS)
    for p in j["profiles"]:
        assert p["model"] == load(p["id"]).raw["model"]
        assert [g["id"] for g in p["groups"]] == [g["id"] for g in load(p["id"]).raw.get("groups") or []]
    ainex = next(p for p in j["profiles"] if p["id"] == "ainex")
    knee = next(c for c in ainex["controls"] if c["id"] == "l_knee")
    assert knee["group"] == "left_leg" and knee["fields"][0]["to_wire"] == {
        "offset": 240.0, "scale": 238.7324187, "integer": True, "min": 0.0, "max": 1000.0}
    assert [r["poll_s"] for r in ainex["reads"]] == [None, 1.0]



def test_the_page_receives_teleops_base_motion_contract():
    """Console spec §3: the browser follows the same profile contracts. The page's base motion is
    built from teleop's own profile data and constants (teleop_core.page_contract): the recorded
    speeds and documented limits, the command and the stop teleop sends, its rates, head axes and
    head read; an arm gets none."""
    from robot_console import teleop_core as tc
    for p in load_all():
        got = next(x for x in all_profiles_json()["profiles"] if x["id"] == p.id)["teleop"]
        if p.is_arm:
            assert got is None, p.id
            continue
        src = p.teleop_base or p.teleop_walk
        assert got["kind"] == p.teleop
        assert {k: (a["speed"], a["limit"]) for k, a in got["axes"].items()} == {k: (a.speed, a.limit) for k, a in src.axes.items()}
        assert got["rate_hz"] == src.rate_hz
        assert got["stop"] == [dataclasses.asdict(o) for o in tc.stop_ops(p)]
        assert got["command_topics"] == [list(x) for x in tc.command_topics(p)]
        assert got["axis_keys"] == [list(x) for x in tc.AXIS_KEYS] and got["motion_keys"] == list(tc.MOTION_KEYS)
        assert (got["call_timeout_s"], got["head_period_s"], got["advertise_settle_s"]) == (
            tc.STOP_CALL_TIMEOUT_S, tc.HEAD_PERIOD_S, tc.ADVERTISE_SETTLE_S)
        assert got["reenable_limitation"] == tc.REENABLE_LIMITATION and got["no_delivery"] == tc.no_delivery_statement(p)
        if p.teleop_walk:
            w = got["walk"]
            assert w["param_template"] == dict(p.teleop_walk.param_template)
            assert [o["msg"] for o in w["start"]] == [o.msg for o in p.teleop_walk.start]
            assert [o["msg"] for o in w["enable"]] == [o.msg for o in p.teleop_walk.enable]
        assert (got["head"] is None) == (p.head is None)
        for axis, h in (p.head or {}).items():
            g = got["head"][axis]
            assert (g["topic"], g["min"], g["max"], g["rate"], g["template"]) == (h.topic, h.min, h.max, h.rate, dict(h.template))
            r, v = p.head_read(axis)
            assert g["read"] == {"read": r.id, "control": v.control, "field": v.field}
