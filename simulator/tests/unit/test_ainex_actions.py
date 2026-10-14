"""The AiNex's action groups on the wire (wire/robots/ainex_actions.py) are the robot
specification's estimated groups, `robots_specs/ainex/action_groups.yml` (named by
ros.yml's motions[action_group].command.estimated_groups), as offsets from the recorded
init pose, the `/ainex_controller/init_pose` parameter of ros.yml -- the record's own groups
and its stand-ins under the vendor's names -- converted to pulses by the servo map, each
written as the .d6a the vendor player reads by that name."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire"), str(SHARED / "wire" / "robots")):
    if p not in sys.path:
        sys.path.insert(0, p)

import registry  # noqa: E402

def _record():
    import yaml

    return yaml.safe_load((Path(registry.get("ainex").folder_path) / "action_groups.yml").read_text())


def _recorded_init_pose():
    import yaml

    iface = yaml.safe_load((Path(registry.get("ainex").folder_path) / "ros.yml").read_text())
    return next(p["value"] for p in iface["parameters"] if p["name"] == "/ainex_controller/init_pose")


def test_the_groups_are_the_records_estimates(monkeypatch):
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import ainex_actions

    robot = registry.get("ainex")
    served = ainex_actions.groups(robot)
    doc = _record()
    # every group of the record, frame for frame, and nothing else
    assert served == {n: [(f["time_ms"], dict(f["offsets_rad"] or {})) for f in g["frames"]]
                      for n, g in doc["groups"].items()}
    # the stand-ins under the vendor's names, among them the record's vendor example, and the
    # record's own groups beside them
    stand_ins = {n for n, g in doc["groups"].items() if g.get("vendor_source")}
    assert {"left_shot", "right_shot", "greet", "twist", "stand", "walk_ready", "hand_open",
            "hand_back"} <= stand_ins
    assert {"wave", "raise_hands", "nod"} <= set(served) - stand_ins
    # the offsets are from the recorded init pose, ros.yml's literal boot value, and every
    # group ends there (its last frame names no joint)
    assert ainex_actions.init_pose(robot) == _recorded_init_pose()
    assert all(frames[-1][1] == {} for frames in served.values())


def test_no_group_is_clamped_by_the_servo_map(monkeypatch):
    """Every frame's pulses lie inside 0-1000 before the writer's clamp (the record's servo
    map, servo_controller.yaml's), so each group plays the motion the record describes."""
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import ainex_actions

    robot = registry.get("ainex")
    ctl = {f"{j}_controller": {"type": "JointPositionController", "joint_name": j,
                               "servo": {"id": sid, "init": init,
                                         "min": 1000 if sign < 0 else 0, "max": 0 if sign < 0 else 1000}}
           for j, (sid, init, sign) in _record()["servos"].items()}
    servo = ainex_actions.servo_map(ctl)
    pose = ainex_actions.init_pose(robot)
    bad = []
    for name, frames in ainex_actions.groups(robot).items():
        for k, (_, offs) in enumerate(frames):
            for joint, (_, init, tpr) in servo.items():
                raw = init + (pose.get(joint, 0.0) + offs.get(joint, 0.0)) * tpr
                if not -0.5 <= raw <= 1000.5:
                    bad.append((name, k, joint, round(raw)))
    assert bad == []


def test_a_frame_becomes_pulses_by_the_servo_map(monkeypatch, tmp_path):
    """A joint the frame names is at init pose + offset, every other at its init angle;
    pulse = clamp(0, 1000, round(init + angle * sign * 1000 / 240 deg))."""
    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    import ainex_actions

    ctl = {"head_tilt_controller": {"type": "JointPositionController", "joint_name": "head_tilt",
                                    "servo": {"id": 24, "init": 500, "min": 0, "max": 1000}},
           "r_sho_roll_controller": {"type": "JointPositionController", "joint_name": "r_sho_roll",
                                     "servo": {"id": 13, "init": 875, "min": 1000, "max": 0}}}
    servo = ainex_actions.servo_map(ctl)
    per_rad = 1000 / 240 * 180 / 3.1415926
    pulses = ainex_actions.frame_pulses(servo, {"head_tilt": 0.0, "r_sho_roll": 1.45},
                                        {"head_tilt": -0.4})
    assert pulses[23] == round(500 - 0.4 * per_rad)
    assert pulses[12] == max(0, min(1000, round(875 - 1.45 * per_rad)))
    assert pulses.count(500) == 22
    # the writer puts one row per frame, in order, with its time
    ctl_file = tmp_path / "servo_controller.yaml"
    import yaml

    ctl_file.write_text(yaml.safe_dump({"controllers": ctl}))
    ainex_actions.main(str(ctl_file), str(tmp_path / "out"))
    rows = sqlite3.connect(tmp_path / "out" / "nod.d6a").execute(
        "select * from ActionGroup").fetchall()
    assert [r[1] for r in rows] == [400, 400, 400, 400]
    # one file per group, by the name the vendor player is given: the vendor names included
    written = {f.stem for f in (tmp_path / "out").glob("*.d6a")}
    assert written == set(_record()["groups"])
    assert {"left_shot", "greet", "stand"} <= written
