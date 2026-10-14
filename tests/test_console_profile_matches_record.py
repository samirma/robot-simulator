"""The console profiles and the robot records agree on the cameras and sensors the view page shows.

Each robot's interface is described twice, each independently derived from the same pinned
authoritative sources (workspace spec §1.4): its robot record (robots_specs/<id>/ros.yml or ros2.yml),
normative for the simulator, and the console profile whose id names it
(robot_console/src/robot_console/profiles/<id>.yaml). Neither is the other's oracle: this check reads
both as data, imports neither project and compares the two symmetrically, over what both describe. A
disagreement names both values and is resolved against the pinned sources (workspace spec §3), never by
taking either side's value as right.

The specifications make some differences compatible rather than disagreements:

* a camera the console marks optional may be one the record serves: the console marks optional a camera
  of an optional add-on, one the authoritative boot does not start or one that may never deliver
  (console spec §1.1, §2.3), and the record serves a camera boot's rows beside the authoritative boot's
  (robot specification §1);
* a profile lists only the streams its page shows (console spec §2.3), so a recorded stream the profile
  does not show is no disagreement;
* a record need not record what a launch other than the authoritative boot and its camera boot serves
  (robot specification §1), so a camera the console marks optional may be absent from it.

A camera or sensor the console requires is one the record serves, of the same type, rate, encoding and
CameraInfo topic.

    uv run --no-project --with pytest --with pyyaml pytest tests/test_console_profile_matches_record.py
"""

import pathlib
import re

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROFILES = ROOT / "robot_console" / "src" / "robot_console" / "profiles"
SPECS = ROOT / "robots_specs"
DEPTH = "16UC1"


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def robots() -> dict:
    """{robot id: record path} of every robot file whose id also names a console profile."""
    out = {}
    for p in sorted(SPECS.glob("*.md")):
        if p.name in ("high_level_spec.md", "SCHEMA.md"):
            continue
        text = p.read_text(encoding="utf-8")
        rid = re.search(r"\*\*Robot id:\*\*\s*`([^`]+)`", text)
        ros = re.search(r"\*\*ROS interface:\*\*\s*`([^`]+)`", text)
        if rid and ros and (PROFILES / f"{rid.group(1)}.yaml").is_file():
            out[rid.group(1)] = ROOT / ros.group(1)
    return out


ROBOTS = robots()


def profile(robot_id):
    return load(PROFILES / f"{robot_id}.yaml")


def record(robot_id):
    return load(ROBOTS[robot_id])


def wire(prof, name):
    """The fully qualified name a profile row names on the wire: a profile with a namespace composes its
    rows as its `compose` says, and its global names stay as they are."""
    ns = prof.get("namespace") or {}
    if not ns.get("default") or name in ns.get("global_names", []):
        return name
    return ns["compose"].format(ns=ns["default"], name=name)


def disagreement(robot_id, what, console, rec) -> str:
    return (f"{robot_id}: {what}: the console profile says {console!r}, the robot record says {rec!r}; "
            "the two descriptions disagree -- resolve it against the pinned sources")


def served(row) -> bool:
    return row is not None and not row.get("optional")


def status(row) -> str:
    return "absent" if row is None else "optional (not served)" if row.get("optional") else "served"


def camera_disagreements(robot_id) -> list:
    prof, rec = profile(robot_id), record(robot_id)
    topics = {t["name"]: t for t in rec["topics"]}
    rows = {c["image_topic"]: c for c in rec["sensors"]["cameras"]}
    out = []
    for c in prof.get("cameras", []):
        name = wire(prof, c["topic"])
        t = topics.get(name)
        optional = bool(c.get("optional"))
        if not optional and not served(t):
            out.append(disagreement(robot_id, f"camera {name}", "required", status(t)))
        if t is None:
            continue
        if t["direction"] != "out":
            out.append(disagreement(robot_id, f"camera {name} direction", "out", t["direction"]))
        if c["type"] != t["type"]:
            out.append(disagreement(robot_id, f"camera {name} type", c["type"], t["type"]))
        if c.get("rate_hz") != t.get("rate"):
            out.append(disagreement(robot_id, f"camera {name} rate", c.get("rate_hz"), t.get("rate")))
        row = rows.get(name)
        if row is not None:
            if c.get("encodings") != [row["encoding"]]:
                out.append(disagreement(robot_id, f"camera {name} encodings", c.get("encodings"),
                                        [row["encoding"]]))
            if (c.get("kind") == "depth") != (row["encoding"] == DEPTH):
                out.append(disagreement(robot_id, f"camera {name} depth stream",
                                        c.get("kind", "color"), row["encoding"]))
            if c.get("camera_info") and row.get("info_topic") \
                    and wire(prof, c["camera_info"]) != row["info_topic"]:
                out.append(disagreement(robot_id, f"camera {name} CameraInfo topic",
                                        wire(prof, c["camera_info"]), row["info_topic"]))
        if c.get("camera_info"):
            info_name = wire(prof, c["camera_info"])
            info = topics.get(info_name)
            if not optional and not served(info):
                out.append(disagreement(robot_id, f"CameraInfo {info_name} of a required camera",
                                        "required", status(info)))
            if info is not None and (info["direction"] != "out" or not info["type"].endswith("CameraInfo")):
                out.append(disagreement(robot_id, f"CameraInfo {info_name}", "an output CameraInfo topic",
                                        f"{info['direction']} {info['type']}"))
    return out


def sensor_disagreements(robot_id) -> list:
    prof, rec = profile(robot_id), record(robot_id)
    topics = {t["name"]: t for t in rec["topics"]}
    out = []
    for s in prof.get("sensors", []):
        name = wire(prof, s["topic"])
        t = topics.get(name)
        if not s.get("optional") and not served(t):
            out.append(disagreement(robot_id, f"sensor {name}", "shown, required", status(t)))
        if t is None:
            continue
        if t["direction"] != "out":
            out.append(disagreement(robot_id, f"sensor {name} direction", "out", t["direction"]))
        if s["type"] != t["type"]:
            out.append(disagreement(robot_id, f"sensor {name} type", s["type"], t["type"]))
    return out


def test_both_descriptions_are_compared():
    """The robots both describe -- a robot record whose id names a console profile -- are compared, and
    there is at least one; each side describes cameras. The console owns its profiles independently
    (workspace spec §2), so a profile with no robot record, or a record with no profile, is outside the
    comparison."""
    assert ROBOTS, "no robot record's id names a console profile"
    for rid in ROBOTS:
        assert profile(rid).get("cameras") and record(rid)["sensors"]["cameras"], rid


@pytest.mark.parametrize("robot_id", sorted(ROBOTS))
def test_the_cameras_both_describe_agree(robot_id):
    problems = camera_disagreements(robot_id)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("robot_id", sorted(ROBOTS))
def test_the_sensors_the_console_shows_agree_with_the_record(robot_id):
    problems = sensor_disagreements(robot_id)
    assert not problems, "\n".join(problems)


def test_a_disagreement_names_both_sides_and_takes_neither():
    """The check's own wording: a disagreement gives both values and sends it to the pinned sources, since
    either side may be the one to correct."""
    text = disagreement("x", "camera /c rate", 15, 30)
    assert "15" in text and "30" in text and "pinned sources" in text
    assert status(None) == "absent" and status({"optional": True}).startswith("optional") \
        and status({}) == "served"
