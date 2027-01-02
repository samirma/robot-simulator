"""Checks of the robot records in robots_specs/ against the robot files robots_specs/<id>.md.

    uv run --with pytest --with pyyaml --with mujoco pytest robots_specs/tests

Meshes must have been fetched first (python3 robots_specs/tools/fetch_meshes.py).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import fetch_meshes  # noqa: E402
import schema  # noqa: E402
import spec_registry  # noqa: E402

SPECS, ROOT = spec_registry.SPECS, spec_registry.ROOT
ROBOTS = spec_registry.robots()

#: Motions each robot's evidence case exercises (workspace spec §3).
REQUIRED_MOTIONS = {
    "myagv": {"drive"},
    "rebot_b601_rs": {"arm", "gripper"},
    "so101": {"arm", "gripper"},
    "ainex": {"head", "walk", "action_group"},
    "rosmaster_x3_plus": {"drive", "arm", "gripper"},
}


sha256 = fetch_meshes.sha256
manifest = fetch_meshes.read_manifest


def ros_file(robot) -> Path:
    return ROOT / robot.ros


def load(robot) -> dict:
    return yaml.safe_load(ros_file(robot).read_text())


# ------------------------------------------------------------------ registry


def test_registry_lists_the_robots():
    assert {r.id for r in ROBOTS} == {"myagv", "rebot_b601_rs", "so101", "ainex",
                                     "rosmaster_x3_plus"}


def test_every_robot_file_is_a_robot_named_by_its_id():
    files = spec_registry.robot_files()
    assert [p.stem for p in files] == sorted(r.id for r in ROBOTS), \
        "every robots_specs/*.md but high_level_spec.md and SCHEMA.md is one robot's file"
    for r in ROBOTS:
        assert r.file.name == f"{r.id}.md"


def test_spec_lists_exactly_the_robot_files():
    text = spec_registry.SPEC.read_text()
    listed = re.findall(r"^\| `([^`]+)` \| (.+?) \| `([^`]+)` \| \[`([^`]+)`\]\(([^)]+)\) \|$", text, re.M)
    assert [(rid, name, kind, f"{rid}.md", f"{rid}.md") for rid, name, kind, *_ in listed] == listed
    assert sorted((rid, name, kind) for rid, name, kind, *_ in listed) == \
        sorted((r.id, r.name, r.kind) for r in ROBOTS)


KINDS = {"mobile_base", "mobile_manipulator", "humanoid", "arm"}


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_robot_file_entries(robot):
    """Each robot file gives the id, identity, kind, embodiment, official URL, pinned sources,
    authoritative boot, documentation URL and the paths of its URDF, official MJCF where one
    exists, MuJoCo model and ROS interface file (robot specification §1; workspace spec §1.2, §2)."""
    b = robot.bullets
    for key in ("Robot id", "Folder", "Manufacturer", "Kind", "Embodiment", "Official URDF",
                "MuJoCo model", "ROS interface", "Authoritative boot", "Documentation"):
        assert b.get(key), f"{robot.file.name} has no '{key}' entry"
    assert robot.kind in KINDS, robot.kind
    assert spec_registry._code(b["Folder"]) == f"robots_specs/{robot.id}/"
    assert any(k.startswith("Official ") and "<http" in v for k, v in b.items()), "no official URL"
    assert "<http" in b["Documentation"]
    assert robot.revisions, "no pinned revision"
    doc = load(robot)
    assert robot.model == f"robots_specs/{robot.id}/{doc['model']['mjcf']}"
    if not doc["model"]["mjcf_official"]:
        assert "derived" in b["MuJoCo model"] and f"robots_specs/{robot.id}/import.md" in b["MuJoCo model"]


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_robot_file_names_the_authoritative_boot(robot):
    """The robot file names the boot's launch file and every vendor data file it loads, at
    a pinned revision recorded in the file (robot specification §1)."""
    boot = load(robot)["boot"]
    text = robot.bullets["Authoritative boot"]
    for row in [boot["launch_files"][0], *(boot.get("data_files") or [])]:
        assert Path(row["path"]).name in text, f"{robot.file.name}: boot entry does not name {row['path']}"
    srcs = {s["id"]: s["revision"] for s in load(robot)["sources"]}
    rev = srcs[boot["launch_files"][0]["source"]]
    assert rev in robot.revisions or all(Path(m).name in robot.section for m in rev.split("!/")), rev


def test_no_yaml_registry():
    stray = [p.name for p in SPECS.glob("*.y*ml")]
    assert not stray, f"the specification is the registry; remove {stray}"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_robot_folder_has_its_files(robot):
    folder = SPECS / robot.id
    assert folder.is_dir()
    assert robot.urdf and (ROOT / robot.urdf).is_file(), robot.urdf
    if robot.mjcf:
        assert (ROOT / robot.mjcf).is_file(), robot.mjcf
    ros = [p.name for p in folder.glob("ros*.yml")]
    assert len(ros) == 1, f"exactly one ros.yml/ros2.yml, found {ros}"
    assert robot.ros == f"robots_specs/{robot.id}/{ros[0]}"
    doc = load(robot)
    if doc["model"]["mjcf"] == "model.xml":
        assert (folder / "model.xml").is_file() and (folder / "import.md").is_file()
        assert "derived" in (folder / "model.xml").read_text()[:2000].lower(), \
            "a converted model is labelled derived"
    official = Path(robot.mjcf).name if robot.mjcf else None
    if official:
        assert official in (doc["model"]["mjcf"], doc["model"].get("official_mjcf"))
    assert doc["model"]["mjcf_official"] == (doc["model"]["mjcf"] == official)


# ------------------------------------------------------------------ interface files


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_schema(robot):
    errors = schema.validate(ros_file(robot))
    assert not errors, "\n".join(errors)


def _broken_copy(tmp_path, robot, change) -> Path:
    doc = load(robot)
    change(doc)
    path = tmp_path / robot.id / ros_file(robot).name
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


@pytest.mark.parametrize("change, error", [
    (lambda d: d["model"]["robot_description"].pop("content"), "robot_description.content"),
    (lambda d: d["sensors"]["imus"][0].update(topic="/not_recorded"), "sensors.imus[0] topic"),
    (lambda d: _camera_boot_authority_key(d), "camera_boot_authority is not part of the schema"),
    (lambda d: d.update(camera_boot_authority="approved_community"), "(and not both)"),
    (lambda d: d["boot"]["commands"].append(d["camera_boot"]["commands"][0]),
     "boot.commands holds the camera boot's launch"),
    (lambda d: d["boot"]["commands"].append("rosrun usb_cam usb_cam_node"),
     "boot.commands holds the camera boot's launch"),
    (lambda d: d["boot"]["launch_files"].append(dict(d["camera_boot"]["files"][0])),
     "boot.launch_files lists the camera boot's"),
    (lambda d: [c.pop("camera_boot") for c in d["sensors"]["cameras"]],
     "no sensors.cameras row is marked camera_boot"),
    (lambda d: d["boot"]["launch_files"][0].update({"GPIO20)": None}), "beyond {source, path, role}"),
    (lambda d: next(t for t in d["topics"] if t["name"] == "/scan").pop("frame_id"), "records no frame_id"),
    (lambda d: d["motions"][0]["feedback"].append({"name": "/odom", "field": "pose.pose (x", "y": None}),
     "feedback[2] must be"),
    (lambda d: d.pop("camera_boot"), "no camera_boot is declared"),
    (lambda d: d.update(camera_boot={"authority": "vendor", "summary": "x", "commands": ["x"],
                                     "files": [{"source": "myagv_ros", "path": "x"}]}),
     "camera_boot.authority"),
    (lambda d: d["sensors"]["lidars"][0].update(intensity={"valid": 10.0}), "intensity needs"),
    (lambda d: d["sensors"]["lidars"][0].pop("intensity"),
     "a ydlidar_ros_driver lidar records its intensity"),
    (lambda d: d["motions"][0]["watchdog"].update(method="read in the driver"),
     "labelled 'derived from source, not measured'"),
    (lambda d: d["motions"][0]["watchdog"].pop("source"), "cites its source lines"),
    (lambda d: d["motions"][0]["watchdog"].update(basis="estimate"), "basis must be source|measured"),
    (lambda d: d["motions"][0]["watchdog"].update(basis="measured", present=True, interval_s=None),
     "interval_s must be a number when present"),
    (lambda d: d["motions"][0]["watchdog"].pop("date"), "watchdog.date missing"),
    (lambda d: next(t for t in d["topics"] if t["name"] == "/move_base/status").pop("frame_id"),
     "records no frame_id"),
    (lambda d: d["tolerances"].append({"figure": "x", "tolerance": {"absolute": 1.0}, "basis": "estimate"}),
     "an estimated tolerance gives its reason in notes"),
    (lambda d: d["topics"][0].update(source="https://github.com/elephantrobotics/myagv_ros/blob/main/x.py#L1"),
     "is not a pinned URL, a zip-member reference or a recorded source id"),
    (lambda d: d["topics"][0].update(notes="as https://www.example.com/page says"), "unpinned URL"),
    (lambda d: d["topics"][0].update(rate="parameter", rate_parameter="/nope"), "only for an optional row"),
    (lambda d: _product_page(d).update(url="https://www.elephantrobotics.com/en/myagv-2023-pi-en/",
                                       revision="myagv-2023-pi-en.html"),
     "a web page with no revision of its own is recorded as the Wayback Machine's raw copy"),
    (lambda d: _product_page(d).update(revision="20260101000000"),
     "an archived copy's revision is its snapshot timestamp"),
    (lambda d: _product_page(d).pop("sha256"), "an archived copy records its sha256"),
    (lambda d: _product_page(d).pop("retrieved"), "an archived copy records when it was retrieved"),
], ids=["no-robot-description-content", "imu-topic-not-recorded", "camera-boot-authority",
        "camera-boot-authority-and-camera-boot", "camera-launch-in-boot",
        "camera-package-in-boot", "camera-launch-file-in-boot", "no-camera-marked",
        "split-boot-row", "no-frame-id", "split-feedback-row", "undeclared-camera-boot",
        "camera-boot-authority-value", "lidar-intensity-incomplete", "ydlidar-without-intensity",
        "watchdog-unlabelled", "watchdog-unsourced", "watchdog-basis", "watchdog-measured-no-interval",
        "watchdog-no-date", "action-status-no-frame-id", "estimated-tolerance-unexplained", "unpinned-source",
        "unpinned-url-in-notes", "rate-parameter-on-a-served-row", "live-web-page-source",
        "archived-copy-revision", "archived-copy-without-digest", "archived-copy-without-date"])
def test_schema_rejects(tmp_path, change, error):
    errors = schema.validate(_broken_copy(tmp_path, spec_registry.by_id()["myagv"], change))
    assert any(error in msg for msg in errors), errors


def _product_page(d):
    """The myAGV record's archived product page row (a Wayback Machine raw copy)."""
    return next(s for s in d["sources"] if s["id"] == "myagv_product_page")


def _camera_boot_authority_key(d):
    """A camera_boot_authority key in place of the camera_boot map, with no row marked
    camera_boot: a form the schema does not have."""
    d.pop("camera_boot")
    d["camera_boot_authority"] = "approved_community"
    for k in ("nodes", "topics", "services", "parameters", "tf"):
        for r in d.get(k) or []:
            r.pop("camera_boot", None)
    for c in d["sensors"]["cameras"]:
        c.pop("camera_boot", None)


def test_schema_rejects_a_camera_boot_authority_key_alone(tmp_path):
    errors = schema.validate(_broken_copy(tmp_path, spec_registry.by_id()["myagv"],
                                          _camera_boot_authority_key))
    assert [m for m in errors if "camera_boot_authority is not part of the schema" in m
            and "(and not both)" not in m], errors


def test_estimated_action_groups():
    """Estimated action groups are labelled robot data, valid against the interface file and
    URDF; only the AiNex, whose vendor groups are in no pinned source, has them."""
    files = sorted(SPECS.glob("*/action_groups.yml"))
    assert [p.parent.name for p in files] == ["ainex"]
    for p in files:
        errors = schema.validate_action_groups(p)
        assert not errors, "\n".join(errors)


def test_vendor_names_have_stand_ins():
    """Every vendor action-group name the pinned AiNex code plays has a stand-in group, an
    estimate citing the vendor line that names it, and the record's vendor example is one
    of them, so it plays."""
    doc = yaml.safe_load((SPECS / "ainex" / "action_groups.yml").read_text())
    iface = yaml.safe_load((SPECS / "ainex" / "ros.yml").read_text())
    stand_ins = {n for n, g in doc["groups"].items() if g.get("vendor_source")}
    played = {"stand", "walk_ready", "greet", "twist", "hand_open", "hand_back", "left_shot",
              "right_shot", "lie_to_stand", "recline_to_stand", "move_up", "put_down",
              "climb_stairs", "descend_stairs", "hurdles", "right_hand_put_block",
              "left_hand_put_block", "raise_right_hand", "crawl_left", "crawl_right", "place_block"}
    assert stand_ins == played
    assert {"wave", "raise_hands", "nod"} <= set(doc["groups"]) - stand_ins
    motion = next(m for m in iface["motions"] if m["id"] == "action_group")
    assert motion["command"]["example"]["data"] in stand_ins


@pytest.mark.parametrize("change, error", [
    (lambda d: d["groups"]["wave"]["frames"][0]["offsets_rad"].update(r_sho_roll=-9.0), "outside the URDF limit"),
    (lambda d: d.update(basis="manufacturer"), "basis: estimate"),
    (lambda d: d.update(smoke_example="no_such_group"), "smoke_example"),
    # r_sho_pitch beyond 0.52 rad (the controller's angle: backward, URDF -0.8) drives servo 14
    # (init 125, flipped) below pulse 0
    (lambda d: d["groups"]["wave"]["frames"][0]["offsets_rad"].update(r_sho_pitch=0.8), "servo pulse range"),
    (lambda d: d["groups"]["nod"]["frames"].pop(), "last frame must be the init pose"),
    (lambda d: d["groups"]["greet"].update(vendor_source="https://github.com/Hiwonder/ainex/blob/main/x.py#L1"),
     "vendor_source"),
], ids=["beyond-limit", "not-an-estimate", "unknown-smoke-example", "beyond-servo-range",
        "not-ending-at-init", "unpinned-vendor-source"])
def test_action_groups_rejects(tmp_path, change, error):
    src = SPECS / "ainex"
    dst = tmp_path / "ainex"
    dst.mkdir()
    for name in ("ros.yml", "ainex.urdf"):
        shutil.copy2(src / name, dst / name)
    doc = yaml.safe_load((src / "action_groups.yml").read_text())
    change(doc)
    (dst / "action_groups.yml").write_text(yaml.safe_dump(doc, sort_keys=False))
    errors = schema.validate_action_groups(dst / "action_groups.yml")
    assert any(error in msg for msg in errors), errors


def test_ainex_home_is_the_init_pose_on_the_urdf_axes():
    """The AiNex controller's angles differ in sign from the URDF's on some joints
    (ros.yml model.joint_directions, SCHEMA.md): the model's `home` keyframe is the boot's
    init pose on the URDF axes, each angle times its direction -- the shoulder rolls and the
    head pan among the flipped joints, so the upper arms hang (docs 1.2.2.2) and a positive
    head pan, the vendor app's left, turns the URDF's -Z head_pan negative."""
    import xml.etree.ElementTree as ET

    doc = load(spec_registry.by_id()["ainex"])
    dirs = schema.joint_directions(doc)
    assert {j for j, d in dirs.items() if d == -1} == {"l_sho_roll", "r_sho_roll", "r_sho_pitch",
                                                         "head_pan", "r_el_pitch"}
    init = next(p["value"] for p in doc["parameters"] if p["name"] == "/ainex_controller/init_pose")
    root = ET.parse(SPECS / "ainex" / "model.xml").getroot()
    joints = [j.get("name") for j in root.find("worldbody").iter("joint")]
    key = root.find("keyframe/key[@name='home']")
    home = dict(zip(joints, [float(v) for v in key.get("qpos").split()][7:]))
    ctrl = dict(zip([a.get("joint") for a in root.find("actuator")], map(float, key.get("ctrl").split())))
    assert set(home) == set(init) == set(dirs) == set(ctrl)
    for j in init:
        assert home[j] == pytest.approx(dirs[j] * init[j], abs=1e-9) == ctrl[j], j
    assert home["l_sho_roll"] < -1.2 and home["r_sho_roll"] > 1.2      # upper arms hanging


def test_rosmaster_robot_description_is_xacros_output_of_the_urdf():
    """The X3 boot loads /robot_description as the output of `xacro --inorder` on
    yahboomcar_X3plus.urdf (bringup.launch L8-L9): the recorded value, robot_description.urdf,
    is xacro's banner naming the file at the robot's workspace path, then the URDF's own
    elements re-serialized, then xacro's closing empty line."""
    import xml.etree.ElementTree as ET

    doc = load(spec_registry.by_id()["rosmaster_x3_plus"])
    row = next(p for p in doc["parameters"] if p["name"] == "/robot_description")
    assert row["value"] == {"file": "robot_description.urdf"}
    text = (SPECS / "rosmaster_x3_plus" / "robot_description.urdf").read_text()
    lines = text.split("\n")
    assert lines[0] == '<?xml version="1.0" ?>' and text.endswith("</robot>\n\n")
    assert lines[2] == ("<!-- |    This document was autogenerated by xacro from "
                        "/root/yahboomcar_ws/src/yahboomcar_description/urdf/yahboomcar_X3plus.urdf | -->")
    assert lines[1] == lines[4] == "<!-- " + "=" * 83 + " -->"

    def canon(el):
        return (el.tag, sorted(el.attrib.items()), (el.text or "").strip(), [canon(c) for c in el])

    urdf = ET.parse(SPECS / "rosmaster_x3_plus" / doc["model"]["urdf"]).getroot()
    assert canon(ET.fromstring(text)) == canon(urdf)


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_files_the_record_serves_are_required_files(robot):
    """Every file the record serves -- a parameter's `{file: X}` value and the boot's
    `model.robot_description.content.file` -- is a required file of the robot (robot
    specification §1, "its required files"): its robot file names it, it is committed (git
    tracks it, unlike the fetched meshes), and it has the digest the record gives it."""
    doc = load(robot)
    content = doc["model"]["robot_description"]["content"]
    files = {p["value"]["file"] for p in doc["parameters"]
             if isinstance(p.get("value"), dict) and "file" in p["value"]}
    if isinstance(content, dict) and "file" in content:
        files.add(content["file"])
    text = robot.file.read_text()
    for name in sorted(files):
        path = f"robots_specs/{robot.id}/{name}"
        assert (ROOT / path).is_file(), path
        assert f"`{path}`" in text, f"{robot.file.name} does not name {path}"
        r = subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=ROOT,
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{path} is required but git does not track it: git add it"
    if isinstance(content, dict) and "file" in content:
        # the official URDF itself carries its digest as model.urdf_sha256
        digest = (doc["model"]["urdf_sha256"] if content["file"] == doc["model"]["urdf"]
                  else content.get("sha256"))
        assert digest, "model.robot_description.content records the file's sha256"
        assert sha256(SPECS / robot.id / content["file"]) == digest


@pytest.mark.parametrize("change, error", [
    (lambda rows: rows[0].update(direction=2), "direction must be 1 or -1"),
    (lambda rows: rows.pop(), "every movable URDF joint once"),
    (lambda rows: rows[0]["joints"].append("r_knee"), "more than one row"),
    (lambda rows: rows[0].pop("source"), "cites no source"),
    (lambda rows: next(r for r in rows if r["basis"] == "estimate").update(notes="the right side"),
     "an estimated direction says so"),
    (lambda rows: rows[0].update(source=["https://github.com/Hiwonder/ainex/blob/main/x.yaml#L1"]),
     "not a recorded source id or a pinned URL"),
], ids=["not-a-sign", "joint-missing", "joint-twice", "unsourced", "estimate-unlabelled", "unpinned"])
def test_schema_rejects_bad_joint_directions(tmp_path, change, error):
    robot = spec_registry.by_id()["ainex"]
    path = _broken_copy(tmp_path, robot, lambda d: change(d["model"]["joint_directions"]))
    shutil.copy2(SPECS / "ainex" / "ainex.urdf", path.parent / "ainex.urdf")
    errors = schema.validate(path)
    assert any(error in msg for msg in errors), errors


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_import_notes_list_the_estimates(robot):
    """import.md distinguishes estimates from manufacturer data under one heading (robot
    specification §1)."""
    text = (SPECS / robot.id / "import.md").read_text()
    assert "\n## Estimates (not manufacturer data)\n" in text


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_name_matches_robot_file(robot):
    assert load(robot)["name"] == robot.name, "name is the robot file's display name (SCHEMA.md)"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_required_motions_recorded(robot):
    ids = {m["id"] for m in load(robot)["motions"]}
    assert REQUIRED_MOTIONS[robot.id] <= ids


def _sources(src) -> frozenset:
    return frozenset([src] if isinstance(src, str) else src or [])


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_watchdog_sources_follow_the_command(robot):
    """A watchdog cites the path of its own command: motions with different command
    endpoints do not share one set of watchdog sources."""
    motions = load(robot)["motions"]
    for a in motions:
        for b in motions:
            if a["command"]["name"] < b["command"]["name"]:
                assert _sources(a["watchdog"].get("source")) != _sources(b["watchdog"].get("source")), \
                    (a["id"], b["id"])


def test_myagv_mapping_and_navigation_endpoints_are_optional_rows():
    """The endpoints of the separate mapping and navigation launches are recorded as optional
    rows (myagv.md; robot specification §1)."""
    doc = load(spec_registry.by_id()["myagv"])
    topics = {t["name"]: t for t in doc["topics"]}
    for name in ("/move_base/global_costmap/costmap", "/move_base/local_costmap/costmap",
                 "/move_base/GlobalPlanner/plan", "/move_base/status"):
        assert topics[name].get("optional") is True, name
    params = [p for p in doc["parameters"] if p.get("optional")]
    for prefix in ("/gmapping/", "/amcl/", "/move_base/"):
        assert any(p["name"].startswith(prefix) for p in params), prefix


def test_myagv_camera_boot_carries_the_image_transport_plugins_of_the_robot_image():
    """The robot image ships image_transport_plugins 1.14.0 (source myagv_image), so the camera
    boot's CameraPublisher carries its compressed, compressedDepth and theora plugins: their
    rows are the camera boot's and served, not optional (robot specification §1: an optional
    plugin is one the sources do not show on the robot's own image), at that release's
    defaults (compressedDepth's png_level 9 in 1.14.0)."""
    doc = load(spec_registry.by_id()["myagv"])
    sources = {s["id"]: s for s in doc["sources"]}
    role = " ".join(sources["image_transport_plugins"]["role"].split())
    assert "release 1.14.0" in role and "installed on the robot image" in role
    assert sources["myagv_image"]["sha256"] and sources["myagv_image"]["retrieved"]
    topics = {t["name"]: t for t in doc["topics"]}
    services = {s["name"] for s in doc["services"] if not s.get("optional")}
    params = {p["name"]: p["value"] for p in doc["parameters"] if not p.get("optional")}
    for plugin in ("compressed", "compressedDepth", "theora"):
        t = topics[f"/usb_cam/image_raw/{plugin}"]
        assert not t.get("optional") and t["camera_boot"] is True and t["frame_id"] == "camera_link"
        assert f"/usb_cam/image_raw/{plugin}/set_parameters" in services
        assert any(k.startswith(f"/usb_cam/image_raw/{plugin}/") for k in params)
        for leaf in ("parameter_descriptions", "parameter_updates"):
            assert not topics[f"/usb_cam/image_raw/{plugin}/{leaf}"].get("optional")
    assert topics["/usb_cam/image_raw/compressed"]["rate"] == 30
    assert params["/usb_cam/image_raw/compressedDepth/png_level"] == 9
    assert params["/usb_cam/image_raw/theora/quality"] == 31


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_no_row_is_left_unrecorded(robot):
    text = ros_file(robot).read_text()
    assert "not enumerated" not in text.lower(), "record the rows instead"


def _record_texts(rid: str) -> dict[str, str]:
    folder = SPECS / rid
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix in (".md", ".yml", ".xml", ".urdf")]
    files.append(SPECS / "tools" / "models" / f"{rid}.py")
    files.append(SPECS / f"{rid}.md")
    return {p.name: p.read_text() for p in files if p.is_file()}


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_no_composite_leftovers(robot):
    """Robots are single bodies (robot specification §2): no robot's record names another
    robot of the registry, as a record of an assembly would."""
    others = {w for o in ROBOTS if o.id != robot.id for w in (o.id, o.name.lower())}
    for name, text in _record_texts(robot.id).items():
        low = text.lower()
        assert not [w for w in sorted(others) if w in low], name


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_pinned_revisions_recorded(robot):
    revs = {s["revision"] for s in load(robot)["sources"]}
    for rev in robot.revisions:
        assert rev in revs, f"{rev} from the spec is not in {robot.ros} sources"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_urdf_digest(robot):
    doc = load(robot)
    urdf = ROOT / robot.urdf
    assert doc["model"]["urdf"] == urdf.name
    assert doc["model"]["urdf_sha256"] == sha256(urdf)
    if "URDF SHA-256" in robot.sha256:
        assert sha256(urdf) == robot.sha256["URDF SHA-256"]


def test_fetch_sources_are_the_spec_pins():
    pins = {rev for r in ROBOTS for rev in r.revisions}
    for key, (_url, rev) in fetch_meshes.GIT.items():
        assert rev in pins, f"fetch_meshes.py pins {key} at {rev}, not a spec revision"
    ws = spec_registry.by_id()["rosmaster_x3_plus"].sha256["Workspace archive SHA-256"]
    assert fetch_meshes.DRIVE["yahboom"]["member_sha256"] == ws
    assert "1SRg1aD_u8kyxxjm4vp0cFYxu8Ddj2sXU" in spec_registry.by_id()["rosmaster_x3_plus"].section


# ------------------------------------------------------------------ meshes


def _in_folder(fn: str) -> str:
    """A URDF mesh filename as a path inside the robot folder (`package://<pkg>/` resolves to it)."""
    m = re.match(r"package://[^/]+/(.*)", fn)
    return m.group(1) if m else fn


def _urdf_meshes(robot) -> set[str]:
    """Every mesh the URDF references (a reference inside an XML comment is none)."""
    return {f"{robot.id}/{_in_folder(el.get('filename'))}"
            for el in ET.parse(ROOT / robot.urdf).getroot().iter("mesh")}


def _mjcf_meshes(path: Path) -> set[str]:
    root = ET.parse(path).getroot()
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "") if comp is not None else ""
    base = (path.parent / meshdir).resolve()
    return {str((base / m.get("file")).resolve().relative_to(SPECS.resolve()))
            for m in root.iter("mesh") if m.get("file")}


def _models(robot) -> list[Path]:
    doc = load(robot)
    paths = [SPECS / robot.id / doc["model"]["mjcf"]]
    if robot.mjcf:
        paths.append(ROOT / robot.mjcf)
    return sorted(set(paths))


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_referenced_meshes_are_in_the_manifest(robot):
    listed = set(manifest())
    refs = _urdf_meshes(robot)
    for model in _models(robot):
        refs |= _mjcf_meshes(model)
    missing = sorted(refs - listed)
    assert not missing, f"not in meshes.sha256: {missing}"


def test_manifest_lists_only_needed_files():
    """meshes.sha256 fetches nothing the robots do not need: a URDF or model reference, a
    texture a referenced COLLADA file loads, or the source of a needed derived file (robot
    specification §1)."""
    listed = manifest()
    need = set()
    for r in ROBOTS:
        need |= _urdf_meshes(r)
        for model in _models(r):
            need |= _mjcf_meshes(model)
    for rel in sorted(need):
        if rel in listed and fetch_meshes.origin_of(rel)[0] == "derive":
            need.add(fetch_meshes.origin_of(rel)[1])
        if re.search(r"\.dae\.m\d+\.obj$", rel):
            need.add(re.sub(r"\.m\d+\.obj$", ".mtl", rel))
    for rel in sorted(p for p in need if p.endswith(".dae") and (SPECS / p).is_file()):
        need |= {str(Path(rel).parent / img) for img in
                 re.findall(r"<init_from>([^<]+\.(?:png|jpe?g))</init_from>", (SPECS / rel).read_text())}
    extra = sorted(p for p in listed if p not in need)
    assert not extra, f"meshes.sha256 lists files nothing needs: {extra}"


def test_manifest_paths_are_repo_relative_and_fetchable():
    for rel in manifest():
        fetch_meshes.origin_of(rel)       # raises when no source provides it
        assert (SPECS / rel.split("/", 1)[0]).is_dir()


def test_meshes_match_the_manifest():
    bad = [p for p, d in manifest().items() if fetch_meshes.sha256(SPECS / p) != d]
    assert not bad, (f"{len(bad)} file(s) missing or mismatched; run "
                     f"python3 robots_specs/tools/fetch_meshes.py: {bad[:5]}")


def test_fetched_meshes_are_not_committed():
    import subprocess
    r = subprocess.run(["git", "ls-files", "robots_specs"], cwd=ROOT, capture_output=True, text=True)
    tracked = set(r.stdout.split())
    assert not tracked & {f"robots_specs/{p}" for p in manifest()}
    r = subprocess.run(["git", "check-ignore", "--no-index", *[f"robots_specs/{p}" for p in manifest()]],
                       cwd=ROOT, capture_output=True, text=True)
    assert len(r.stdout.split()) == len(manifest()), "every fetched file is git-ignored"


# ------------------------------------------------------------------ MuJoCo


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_models_load_in_mujoco(robot):
    mujoco = pytest.importorskip("mujoco")
    for path in _models(robot):
        model = mujoco.MjModel.from_xml_path(str(path))
        assert model.nbody > 1 and model.njnt > 0, path.name


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_model_conventions(robot):
    mujoco = pytest.importorskip("mujoco")
    doc = load(robot)
    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / doc["model"]["mjcf"]))
    free = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    if robot.kind == "arm":
        assert not free, "an arm is fixed where it is placed"
    else:
        assert free == ["root"], "a mobile robot has one freejoint named root"
    cams = {model.camera(i).name for i in range(model.ncam)}
    for c in doc["sensors"]["cameras"]:
        if not c.get("optional"):
            assert c["frame_id"] in cams, f"no <camera name={c['frame_id']!r}>"
            res = [int(v) for v in model.cam_resolution[model.camera(c["frame_id"]).id]]
            assert res == [c["width"], c["height"]], (c["frame_id"], res)
    keys = {model.key(i).name for i in range(model.nkey)}
    assert "home" in keys
    _check_camera_mounts(mujoco, model, doc)
    _check_actuators(mujoco, model, ros_file(robot).read_text())


def _rpy_matrix(roll, pitch, yaw) -> np.ndarray:
    """URDF fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


#: A MuJoCo camera looks along its -z with x right and y up; in the frame a record names it
#: by, that is (columns) -y, z, -x of a link frame (x forward, z up) or x, -y, -z of an
#: optical frame (z forward, x right, y down).
CAMERA_AXES = {"link": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
               "optical": np.diag([1.0, -1.0, -1.0])}


def _check_camera_mounts(mujoco, model, doc) -> None:
    """SCHEMA.md, MuJoCo model conventions: each camera the interface publishes is at the
    recorded mount, relative to the mount's parent body at the home pose: position within
    0.1 mm, orientation within 1e-4 rad."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    for c in doc["sensors"]["cameras"]:
        if c.get("optional"):
            continue
        cam, mount = model.camera(c["frame_id"]).id, c["mount"]
        body = model.body(mount["parent"].lstrip("/")).id
        parent = data.xmat[body].reshape(3, 3)
        local = parent.T @ (data.cam_xpos[cam] - data.xpos[body])
        err = float(np.linalg.norm(local - np.asarray(mount["xyz"], float)))
        assert err <= 1e-4, f"camera {c['frame_id']} is {err * 1000:.2f} mm from its recorded mount"
        axes = CAMERA_AXES[mount.get("axes", "optical" if "optical" in c["frame_id"] else "link")]
        rot = parent.T @ data.cam_xmat[cam].reshape(3, 3) @ axes.T
        cos = (np.trace(_rpy_matrix(*mount["rpy"]).T @ rot) - 1) / 2
        ang = math.acos(max(-1.0, min(1.0, cos)))
        assert ang <= 1e-4, f"camera {c['frame_id']} is turned {ang:.2e} rad from its recorded mount"


def _check_actuators(mujoco, model, interface: str) -> None:
    """SCHEMA.md, MuJoCo model conventions: an actuator on a joint is named after the
    joint; an actuator on a tendon drives a fixed tendon over joints that `<equality><joint>`
    constraints tie together, and is named as the interface names the drive; no joint is
    moved by more than one actuator."""
    moved = []
    for i in range(model.nu):
        name = model.actuator(i).name
        trn, obj = model.actuator_trntype[i], model.actuator_trnid[i, 0]
        if trn == mujoco.mjtTrn.mjTRN_JOINT:
            joint = model.joint(obj).name
            assert name == joint, f"actuator {name!r} on joint {joint!r} is named after it"
            moved.append(joint)
            continue
        assert trn == mujoco.mjtTrn.mjTRN_TENDON, f"actuator {name!r} drives a joint or a tendon"
        adr, num = model.tendon_adr[obj], model.tendon_num[obj]
        assert num > 0 and all(model.wrap_type[adr + k] == mujoco.mjtWrap.mjWRAP_JOINT
                               for k in range(num)), f"actuator {name!r}: a fixed tendon"
        coupled = {int(model.wrap_objid[adr + k]) for k in range(num)}
        assert len(coupled) > 1, f"actuator {name!r}: its tendon couples several joints"
        group = {j: j for j in coupled}

        def root(j):
            while group[j] != j:
                j = group[j]
            return j

        for e in range(model.neq):
            a, b = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
            if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and a in coupled and b in coupled:
                group[root(a)] = root(b)
        names = sorted(model.joint(j).name for j in coupled)
        assert len({root(j) for j in coupled}) == 1, \
            f"actuator {name!r}: joint equalities tie all of {names}"
        assert re.search(rf"\b{re.escape(name)}\b", interface), \
            f"actuator {name!r}: the interface names the drive"
        moved += names
    twice = sorted({j for j in moved if moved.count(j) > 1})
    assert not twice, f"joints moved by more than one actuator: {twice}"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_model_keeps_the_urdf_effort_limits(robot):
    """Robot specification §1: the imported model preserves the URDF's velocity and effort
    limits. Each URDF joint with an effort limit carries it as its `actuatorfrcrange`;
    MuJoCo holds no joint velocity limit, so import.md documents the URDF's velocity and
    effort limits and what the model does with them."""
    mujoco = pytest.importorskip("mujoco")
    doc = load(robot)
    urdf = ET.parse(ROOT / robot.urdf).getroot()
    limited = {j.get("name"): j.find("limit") for j in urdf.iter("joint")
               if j.find("limit") is not None and j.find("limit").get("effort")}
    if not limited:
        return
    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / doc["model"]["mjcf"]))
    joints = {model.joint(i).name for i in range(model.njnt)}
    for name, lim in limited.items():
        # the SO-101's official URDF names its joints without the boot's `_joint`
        jid = model.joint(name if name in joints else f"{name}_joint").id
        effort = float(lim.get("effort"))
        assert model.jnt_actfrclimited[jid], f"{name}: no actuatorfrcrange (URDF effort {effort})"
        assert np.allclose(model.jnt_actfrcrange[jid], [-effort, effort]), \
            f"{name}: actuatorfrcrange {list(model.jnt_actfrcrange[jid])}, URDF effort {effort}"
    assert "Velocity and effort limits" in (SPECS / robot.id / "import.md").read_text()


#: The AiNex's documented servos (import.md, adaptation 8): stall torque in kg.cm by class;
#: the elbows, grippers and head are HX-12H, every other joint HX-35H / HX-35HM.
AINEX_STALL_KGCM = {"servo35": 35, "servo12": 12}


def _ainex_servo_class(joint):
    base = joint[2:] if joint[:2] in ("l_", "r_") else joint
    return "servo12" if base.startswith(("el_", "head_")) or base == "gripper" else "servo35"


def test_ainex_actuators_do_not_exceed_the_documented_servos():
    """Robot specification §1: conversion must not exceed the robot's documented
    capabilities. No AiNex position actuator applies more than its servo's documented stall
    torque (35 kg.cm, 12 kg.cm for the elbows, grippers and head), while each hinge keeps the
    URDF's 6 N m effort as its own limit (test_model_keeps_the_urdf_effort_limits)."""
    mujoco = pytest.importorskip("mujoco")
    robot = spec_registry.by_id()["ainex"]
    model = mujoco.MjModel.from_xml_path(str(SPECS / "ainex" / load(robot)["model"]["mjcf"]))
    assert model.nu == 24
    for i in range(model.nu):
        joint = model.joint(model.actuator_trnid[i][0]).name
        stall = AINEX_STALL_KGCM[_ainex_servo_class(joint)] * 0.0980665
        assert model.actuator_forcelimited[i], joint
        lo, hi = model.actuator_forcerange[i]
        assert -stall - 1e-9 <= lo and hi <= stall + 1e-9, \
            f"{joint}: forcerange [{lo}, {hi}] exceeds the servo's {stall:.4f} N m stall torque"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_model_keeps_the_urdf_joint_dynamics(robot):
    """Robot specification §1: the pinned manufacturer model is the source of the model's
    properties. Every URDF joint's <dynamics> is the hinge's damping and (Coulomb) friction
    loss."""
    mujoco = pytest.importorskip("mujoco")
    urdf = ET.parse(ROOT / robot.urdf).getroot()
    dyn = {j.get("name"): j.find("dynamics") for j in urdf.iter("joint")
           if j.find("dynamics") is not None}
    if not dyn:
        return
    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / load(robot)["model"]["mjcf"]))
    for name, d in dyn.items():
        dof = model.jnt_dofadr[model.joint(name).id]
        assert model.dof_damping[dof] == pytest.approx(float(d.get("damping", 0))), name
        assert model.dof_frictionloss[dof] == pytest.approx(float(d.get("friction", 0))), name


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_model_settles_on_a_floor(robot):
    """The model, dropped onto a plane (arms fixed above it), stays finite for 1 s."""
    mujoco = pytest.importorskip("mujoco")
    doc = load(robot)
    path = SPECS / robot.id / doc["model"]["mjcf"]
    spec = mujoco.MjSpec.from_file(str(path))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)), "simulation diverged"


#: Robots whose recorded boot (incl. an approved camera boot) serves a required camera.
REQUIRED_CAMERA = {"myagv", "ainex", "rosmaster_x3_plus", "rebot_b601_rs", "so101"}


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_required_cameras_are_not_optional(robot):
    doc = load(robot)
    required = [c for c in doc["sensors"]["cameras"] if not c.get("optional")]
    assert bool(required) == (robot.id in REQUIRED_CAMERA)
    topics = {t["name"]: t for t in doc["topics"]}
    for c in required:
        assert not topics[c["image_topic"]].get("optional")


def test_myagv_camera_sees_none_of_the_robot():
    """The myAGV's camera looks out of the window in its chassis front face (ros.yml
    sensors.cameras mount; import.md, Sensors), from where the real camera sees no part of the
    robot. Robot at home, every visual and collision geom counted: a grid of rays across the
    model camera's field of view hits none of them (rays meet surfaces from either side, so a
    lens inside a geom fails too), and a segmentation render from the camera with the near
    plane at 0.1 mm (nothing clipped) holds no robot pixel."""
    mujoco = pytest.importorskip("mujoco")
    doc = load(spec_registry.by_id()["myagv"])
    (c,) = [c for c in doc["sensors"]["cameras"] if not c.get("optional")]
    model = mujoco.MjModel.from_xml_path(str(SPECS / "myagv" / doc["model"]["mjcf"]))
    model.vis.global_.offwidth, model.vis.global_.offheight = c["width"], c["height"]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    cid = model.camera(c["frame_id"]).id
    tan_v = math.tan(math.radians(float(model.cam_fovy[cid])) / 2)
    tan_h = tan_v * c["width"] / c["height"]
    rot = data.cam_xmat[cid].reshape(3, 3)
    groups, hit = np.array([1, 1, 1, 1, 0, 0], np.uint8), np.zeros(1, np.int32)
    struck = set()
    for u in np.linspace(-tan_h, tan_h, 33):
        for v in np.linspace(-tan_v, tan_v, 25):
            ray = rot @ np.array([u, v, -1.0])
            if mujoco.mj_ray(model, data, data.cam_xpos[cid], ray / np.linalg.norm(ray),
                             groups, 1, -1, hit) >= 0:
                struck.add(model.body(model.geom_bodyid[hit[0]]).name)
    assert not struck, f"rays across the camera's view hit the robot's bodies {sorted(struck)}"
    try:
        renderer = mujoco.Renderer(model, height=c["height"], width=c["width"])
    except Exception as exc:  # no offscreen OpenGL context on this host
        pytest.skip(f"no offscreen OpenGL context: {exc}")
    opt = mujoco.MjvOption()
    opt.geomgroup[:4] = 1  # visual (group 2) and collision (group 3) geoms
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=c["frame_id"], scene_option=opt)
    for eye in range(2):  # near plane at 0.1 mm, the field of view kept
        cam = renderer.scene.camera[eye]
        s = 1e-4 / cam.frustum_near
        cam.frustum_near *= s
        cam.frustum_top *= s
        cam.frustum_bottom *= s
        cam.frustum_center *= s
        cam.frustum_width *= s
    seg = renderer.render()
    renderer.close()
    ids, types = seg[..., 0], seg[..., 1]
    own = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
    seen = {f"geom {g} of body {model.body(model.geom_bodyid[g]).name}": int(np.sum(own & (ids == g)))
            for g in sorted(set(ids[own].tolist()))}
    assert not seen, f"the camera sees the robot (pixels): {seen}"


def test_rebot_wrist_camera_is_the_d405_of_seeeds_guide():
    """The B601-RS camera rows are the RealSense D405 of Seeed's grasping guide, from an
    approved community camera boot: global names under /camera/camera, 640x360 at 30 Hz, the
    colour optical frame, on the gripper_end body (robots_specs/rebot_b601_rs/import.md)."""
    doc = load(spec_registry.by_id()["rebot_b601_rs"])
    assert doc["camera_boot"]["authority"] == "approved_community"
    assert any("realsense2_camera rs_launch.py" in c for c in doc["camera_boot"]["commands"])
    assert not any("realsense2_camera" in c for c in doc["boot"]["commands"])
    cams = {c["id"]: c for c in doc["sensors"]["cameras"] if not c.get("optional")}
    assert set(cams) == {"d405_color", "d405_depth", "d405_depth_rect"}
    assert all(c["camera_boot"] is True for c in cams.values())
    want = {"d405_color": ("/camera/camera/color/image_raw", "rgb8", "camera_color_optical_frame"),
            "d405_depth": ("/camera/camera/aligned_depth_to_color/image_raw", "16UC1",
                           "camera_color_optical_frame"),
            "d405_depth_rect": ("/camera/camera/depth/image_rect_raw", "16UC1", "camera_depth_optical_frame")}
    for cid, (topic, enc, frame) in want.items():
        c = cams[cid]
        assert (c["image_topic"], c["encoding"]) == (topic, enc)
        assert c["info_topic"] == topic.rsplit("/", 1)[0] + "/camera_info"
        assert (c["width"], c["height"], c["rate"]) == (640, 360, 30)
        assert c["frame_id"] == frame
        assert c["mount"]["parent"] == "gripper_end"
        assert c["intrinsics"]["basis"] == "estimate"
    nodes = {n["name"] for n in doc["nodes"] if not n.get("optional")}
    assert "/camera/camera" in nodes
    assert not [t for t in doc["topics"] if t["name"].startswith("/camera/")
                and not t["name"].startswith("/camera/camera/")]
    tf = {(r["parent"], r["child"]) for r in doc["tf"]}
    assert {("camera_link", "camera_color_frame"), ("camera_color_frame", "camera_color_optical_frame"),
            ("camera_link", "camera_depth_frame"), ("camera_depth_frame", "camera_depth_optical_frame")} <= tf
    # neither boot publishes the wrist mount: camera_link is the root of the camera's own frames
    # (the mount is the cameras' recorded `mount` only)
    assert not [p for p, c in tf if c == "camera_link"]
    assert not any("static_transform_publisher" in c for c in doc["camera_boot"]["commands"])


#: rs_launch.py options (realsense-ros 9a11121) that are off at the reBot camera boot's arguments
#: and would add endpoints: an optional row of that camera boot must name one of them.
REBOT_OFF_LAUNCH_OPTIONS = {
    "pointcloud.enable", "enable_infra", "enable_infra1", "enable_infra2", "enable_rgbd", "enable_sync",
    "enable_gyro", "enable_accel", "enable_motion", "diagnostics_period", "tf_publish_rate", "enable_safety",
    "enable_labeled_point_cloud", "enable_occupancy", "colorizer.enable", "decimation_filter.enable",
    "rotation_filter.enable", "spatial_filter.enable", "temporal_filter.enable", "disparity_filter.enable",
    "hole_filling_filter.enable", "hdr_merge.enable", "initial_reset", "rosbag_filename",
}


#: Every command input of each record: the recorded `in` topics, services and actions that
#: move or power a motor, servo, joint or wheel, the gamepads' rumble motors, the lidars' spin
#: motors and the X3 camera's fan included (lights, buzzers, displays and camera settings are
#: not actuation).
COMMAND_INPUTS = {
    "myagv": {"/cmd_vel", "/start_scan", "/stop_scan"},
    "ainex": {
        "/walking/command", "/walking/set_param", "/app/set_action", "/head_pan_controller/command",
        "/head_tilt_controller/command", "/app/set_walking_param", "/walking/init_pose", "/app/enter",
        "/app/set_running", "/app/set_target_color", "/ros_robot_controller/bus_servo/set_position",
        "/ros_robot_controller/bus_servo/set_state", "/ros_robot_controller/pwm_servo/set_state",
        "/ros_robot_controller/set_motor", "/ros_robot_controller/set_motor_duty", "/joy/set_feedback"},
    "rebot_b601_rs": {
        "/rebotarm/follow_joint_trajectory", "/rebotarm/gripper/command", "/rebotarm/move_to_pose",
        "/rebotarm/move_to_pose_ik", "/rebotarm/enable", "/rebotarm/disable", "/rebotarm/safe_home",
        "/rebotarm/gravity_compensation/start", "/rebotarm/gravity_compensation/stop", "/rebotarm/set_zero",
        "/rebotarm/gripper/set", "/rebotarm/gripper/open", "/rebotarm/gripper/close",
        "/rebotarm/gripper/cmd/mit", "/rebotarm/gripper/cmd/pos_vel",
        *(f"/rebotarm/joints/joint{i}/cmd/{k}" for i in range(1, 7) for k in ("mit", "pos_vel"))},
    "so101": {"/joint_trajectory_controller/joint_trajectory",
              "/joint_trajectory_controller/follow_joint_trajectory",
              "/joint_trajectory_controller/speed_scaling_input", "/gripper_controller/gripper_cmd",
              "/controller_manager/switch_controller",
              "/controller_manager/set_hardware_component_state"},
    "rosmaster_x3_plus": {"/cmd_vel", "/TargetAngle", "/driver_node/set_parameters", "/joy/set_feedback",
                          "/start_scan", "/stop_scan", "/camera/set_fan_work_mode"},
}


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_every_command_input_records_units_limits_and_watchdog(robot):
    """Robot specification §1: each command's units and limits, and whether it has a watchdog
    or timeout. Every command input is a motion's command (motions[], with its fields and
    watchdog) or carries its own `command` with fields and a watchdog (SCHEMA.md, Command
    inputs); no other row carries one."""
    doc = load(robot)
    rows = {r["name"]: r for k in ("topics", "services", "actions") for r in doc.get(k) or []}
    in_motions = schema.motion_endpoints(doc)
    want = COMMAND_INPUTS[robot.id]
    assert want <= set(rows), sorted(want - set(rows))
    for name in sorted(want):
        row = rows[name]
        assert not row.get("optional"), name
        if name in in_motions:
            continue
        cmd = row.get("command")
        assert cmd, f"{name}: a command input records its units, limits and watchdog"
        assert isinstance(cmd.get("fields"), list) and isinstance(cmd.get("watchdog"), dict), name
    extra = sorted(n for n, r in rows.items() if "command" in r and n not in want)
    assert not extra, f"rows with a command block that are not command inputs: {extra}"


@pytest.mark.parametrize("change, error", [
    (lambda r: r["command"]["fields"][0].pop("unit"), "needs field, unit, min, max and source"),
    (lambda r: r["command"]["fields"][0].update(min=None, max=None, notes=None), "says so in its notes"),
    (lambda r: r["command"]["watchdog"].update(method="no timer"), "labelled 'derived from source, not measured'"),
    (lambda r: r["command"].pop("watchdog"), "watchdog missing"),
], ids=["field-unit", "unbounded-unexplained", "watchdog-unlabelled", "no-watchdog"])
def test_schema_rejects_bad_command_inputs(tmp_path, change, error):
    def broken(d):
        change(next(r for r in d["topics"] if r["name"] == "/ros_robot_controller/set_motor"))
    errors = schema.validate(_broken_copy(tmp_path, spec_registry.by_id()["ainex"], broken))
    assert any(error in msg for msg in errors), errors


#: The 80 `configurable_parameters` of realsense2_camera/launch/rs_launch.py at realsense-ros
#: 9a11121700cb4780e273e34141f6402fe184321d, which the launch passes to the node as parameters.
RS_LAUNCH_ARGUMENTS = """
camera_name camera_namespace serial_no usb_port_id device_type config_file json_file_path
initial_reset accelerate_gpu_with_glsl rosbag_filename rosbag_loop log_level output enable_color
rgb_camera.color_profile rgb_camera.color_format rgb_camera.enable_auto_exposure enable_depth
enable_infra enable_infra1 enable_infra2 depth_module.depth_profile depth_module.depth_format
depth_module.infra_profile depth_module.infra_format depth_module.infra1_format
depth_module.infra2_format depth_module.color_profile depth_module.color_format
depth_module.exposure depth_module.gain depth_module.hdr_enabled
depth_module.enable_auto_exposure depth_module.exposure.1 depth_module.gain.1
depth_module.exposure.2 depth_module.gain.2 enable_sync depth_module.inter_cam_sync_mode
enable_rgbd enable_gyro enable_accel enable_motion gyro_fps accel_fps motion_fps
unite_imu_method clip_distance occupancy_max_range angular_velocity_cov linear_accel_cov
diagnostics_period publish_tf tf_publish_rate pointcloud.enable pointcloud.stream_filter
pointcloud.stream_index_filter pointcloud.ordered_pc pointcloud.allow_no_texture_points
align_depth.enable colorizer.enable decimation_filter.enable rotation_filter.enable
rotation_filter.rotation spatial_filter.enable temporal_filter.enable disparity_filter.enable
hole_filling_filter.enable hdr_merge.enable wait_for_device_timeout reconnect_timeout
base_frame_id tf_prefix decimation_filter.filter_magnitude enable_safety
safety_camera.safety_mode enable_labeled_point_cloud
depth_mapping_camera.labeled_point_cloud_profile enable_occupancy
depth_mapping_camera.occupancy_profile
""".split()


def test_rebot_camera_node_parameters_account_for_every_launch_argument():
    """Robot specification §1 (every parameter): each rs_launch.py argument is either a recorded
    parameter of /camera/camera or named in the node's notes as one the node does not declare on
    the D405, and the node declares none of the recorded ones twice. The launch arguments the node
    declares are served; an optional parameter row is one an off option adds (checked by
    test_rebot_optional_camera_boot_rows_name_an_option_that_is_off)."""
    doc = load(spec_registry.by_id()["rebot_b601_rs"])
    assert len(RS_LAUNCH_ARGUMENTS) == 80
    params = [p["name"] for p in doc["parameters"] if p.get("node") == "/camera/camera"]
    assert len(params) == len(set(params))
    notes = next(n for n in doc["nodes"] if n["name"] == "/camera/camera")["notes"]
    undeclared = [a for a in RS_LAUNCH_ARGUMENTS if a not in params]
    unexplained = [a for a in undeclared if not re.search(rf"(?<![\w.]){re.escape(a)}(?![\w.])", notes)]
    assert not unexplained, f"rs_launch.py arguments neither recorded nor explained: {unexplained}"
    rows = [p for p in doc["parameters"] if p.get("node") == "/camera/camera"]
    assert all(p.get("camera_boot") for p in rows)
    assert not [p["name"] for p in rows if p.get("optional") and p["name"] in RS_LAUNCH_ARGUMENTS]


def test_rebot_optional_camera_boot_rows_name_an_option_that_is_off():
    """Robot specification §1: the camera boot's rows are served like the authoritative boot's;
    one that exists only when an option of the camera boot's own launch is set is `optional`,
    and its notes name that rs_launch.py option, which the recorded command leaves off."""
    doc = load(spec_registry.by_id()["rebot_b601_rs"])
    command = " ".join(doc["camera_boot"]["commands"])
    rows = [(kind, row) for kind in ("nodes", "topics", "services", "actions", "parameters", "tf")
            for row in doc.get(kind) or []] + [("cameras", c) for c in doc["sensors"]["cameras"]]
    for kind, row in rows:
        if not (row.get("camera_boot") and row.get("optional")):
            continue
        what = row.get("name") or row.get("id") or f"{row.get('parent')} -> {row.get('child')}"
        text = " ".join(str(row.get(k) or "") for k in ("notes", "hardware"))
        named = {o for o in REBOT_OFF_LAUNCH_OPTIONS if re.search(rf"(?<![\w.]){re.escape(o)}(?![\w.])", text)}
        assert named, f"{kind} {what}: an optional camera-boot row names the rs_launch.py option it needs"
        assert not any(f"{o}:=" in command for o in named), f"{kind} {what}: the camera boot sets {named}"


def test_rebot_parameter_descriptors_are_the_declared_ones():
    """Every reBot parameter records the descriptor its node declares (SCHEMA.md, parameters): rclcpp's
    QoS overrides are read-only, every realsense setParam parameter is dynamically typed, the D405's
    Stereo Module options carry the ranges librealsense's D405 description gives (labelled estimates)
    and the processing blocks' ranges come from librealsense's source."""
    doc = load(spec_registry.by_id()["rebot_b601_rs"])
    rows = {(p["node"], p["name"]): p["descriptor"] for p in doc["parameters"]}
    assert all(d["read_only"] == n.startswith("qos_overrides.") for (_, n), d in rows.items())
    cam = {n: d for (node, n), d in rows.items() if node == "/camera/camera"}
    static = {"serial_no", "usb_port_id", "device_type", "wait_for_device_timeout", "reconnect_timeout",
              "rosbag_filename", "initial_reset", "diagnostic_updater.period", "diagnostic_updater.use_fqn"}
    assert all(d["dynamic_typing"] != (n in static or n.endswith(".enable_pub_plugins")) for n, d in cam.items())
    assert cam["depth_module.exposure"]["integer_range"] == {"from_value": 1, "to_value": 165000, "step": 1}
    assert cam["depth_module.exposure"]["basis"] == "estimate"
    assert cam["unite_imu_method"]["integer_range"] == {"from_value": 0, "to_value": 2, "step": 0}
    assert cam["decimation_filter.filter_magnitude"]["integer_range"]["to_value"] == 8
    assert "basis" not in cam["decimation_filter.filter_magnitude"]
    for n, d in cam.items():
        if d.get("basis") == "estimate":
            assert any("unit-tests/dds/d405.py" in s for s in d["source"]), n
    ctl = {n: d for (node, n), d in rows.items() if node == "/reBotArmController"}
    assert ctl and all(not d["dynamic_typing"] and "integer_range" not in d for d in ctl.values())


def test_rosmaster_arm_camera_is_the_usb_cam_of_yahboom_s_camera_launch():
    """The ROSMASTER X3 PLUS's wrist USB camera (URDF mono_link) is served as Yahboom's
    usb_cam-test.launch, run beside the bringup, starts it (robots_specs/rosmaster_x3_plus/
    import.md A6): /usb_cam with the launch's parameters, rgb8 640x480 at 30 Hz in frame
    usb_cam, an uncalibrated CameraInfo, its capture and calibration services and
    web_video_server; image_view only as an optional row; no transform to usb_cam (none of
    the vendor's launches attaches it to mono_link); a model camera on mono_link with the
    recorded field of view, looking along the lens axis (+z of mono_link)."""
    mujoco = pytest.importorskip("mujoco")
    robot = spec_registry.by_id()["rosmaster_x3_plus"]
    doc = load(robot)
    assert doc["interface_authority"] == "manufacturer" and "camera_boot_authority" not in doc
    # the boot is the vendor's bringup alone; the camera is served by the declared camera
    # boot beside it, whose rows are served (marked camera_boot, not optional)
    assert not any("usb_cam" in c for c in doc["boot"]["commands"])
    cb = doc["camera_boot"]
    assert cb["authority"] == "manufacturer"
    assert any("usb_cam usb_cam-test.launch" in c for c in cb["commands"])
    assert {r["path"].rsplit("/", 1)[-1] for r in cb["files"]} >= {
        "voice_ctrl_colorTracker.launch", "7. Web page real-time monitoring.pdf"}
    cams = {c["id"]: c for c in doc["sensors"]["cameras"] if not c.get("optional")}
    c = cams["arm_usb_camera"]
    assert c["camera_boot"] is True
    assert (c["image_topic"], c["info_topic"], c["frame_id"], c["encoding"]) == \
        ("/usb_cam/image_raw", "/usb_cam/camera_info", "usb_cam", "rgb8")
    assert (c["width"], c["height"], c["rate"]) == (640, 480, 30)
    intr = c["intrinsics"]
    assert intr["basis"] == "uncalibrated" and intr["d"] == [] and intr["distortion_model"] == ""
    assert [intr[k] for k in ("fx", "fy", "cx", "cy")] == [0.0] * 4
    assert c["mount"]["parent"] == "mono_link" and c["hfov_basis"] == "estimate"
    nodes = {n["name"]: n for n in doc["nodes"]}
    assert not nodes["/usb_cam"].get("optional") and not nodes["/web_video_server"].get("optional")
    assert nodes["/usb_cam"]["camera_boot"] is True and nodes["/web_video_server"]["camera_boot"] is True
    assert nodes["/image_view"]["optional"] is True
    topics = {t["name"]: t for t in doc["topics"]}
    for name in ("/usb_cam/image_raw", "/usb_cam/camera_info"):
        assert topics[name]["nodes"] == ["/usb_cam"] and not topics[name].get("optional")
        assert topics[name]["frame_id"] == "usb_cam" and topics[name]["rate"] == 30
    assert not topics["/usb_cam/camera_info"].get("latched")
    services = {s["name"]: s["type"] for s in doc["services"] if not s.get("optional")}
    assert services["/usb_cam/start_capture"] == services["/usb_cam/stop_capture"] == "std_srvs/Empty"
    assert services["/usb_cam/set_camera_info"] == "sensor_msgs/SetCameraInfo"
    params = {p["name"]: p["value"] for p in doc["parameters"] if not p.get("optional")}
    # image_transport's compressed, compressedDepth and theora plugins (installed on the robot image:
    # Yahboom's colorHSV.py L45 subscribes to the compressed topic) are served alike
    for plugin in ("compressed", "compressedDepth", "theora"):
        t = topics[f"/usb_cam/image_raw/{plugin}"]
        assert not t.get("optional") and t["camera_boot"] is True and t["frame_id"] == "usb_cam"
        assert f"/usb_cam/image_raw/{plugin}/set_parameters" in services
        assert any(k.startswith(f"/usb_cam/image_raw/{plugin}/") for k in params)
    assert topics["/usb_cam/image_raw/compressed"]["rate"] == 30
    assert "colorHSV.py#L45" in " ".join(topics["/usb_cam/image_raw/compressed"]["source"])
    t = topics["/usb_cam/image_raw/theora"]
    assert not t.get("optional") and t["type"] == "theora_image_transport/Packet"
    assert "/usb_cam/image_raw/theora/set_parameters" in services
    assert params["/usb_cam/image_raw/theora/quality"] == 31
    assert {k: v for k, v in params.items() if k.startswith("/usb_cam/")
            and not k.startswith("/usb_cam/image_raw/")} == {
        "/usb_cam/video_device": "/dev/video0", "/usb_cam/image_width": 640,
        "/usb_cam/image_height": 480, "/usb_cam/pixel_format": "yuyv",
        "/usb_cam/camera_frame_id": "usb_cam", "/usb_cam/io_method": "mmap"}
    # only laser_usb_bringup.launch (the USB camera instead of the Astra) has transforms to
    # usb_cam, optional rows; none of them is at the wrist
    to_cam = [r for r in doc["tf"] if r["child"].lstrip("/") == "usb_cam"]
    assert {r["parent"] for r in to_cam} == {"/base_link", "/camera_link"}
    assert all(r["optional"] for r in to_cam)
    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / doc["model"]["mjcf"]))
    cam = model.camera("usb_cam")
    assert model.body(int(model.cam_bodyid[cam.id])).name == "mono_link"
    hfov = math.degrees(2 * math.atan(math.tan(math.radians(float(model.cam_fovy[cam.id])) / 2)
                                      * 640 / 480))
    assert abs(hfov - c["hfov_deg"]) < 1e-3
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    look = -data.cam_xmat[cam.id].reshape(3, 3)[:, 2]
    lens = data.xmat[model.body("mono_link").id].reshape(3, 3)[:, 2]
    assert float(look @ lens) > 1 - 1e-9


def test_rosmaster_lidar_intensity_is_the_sdk_default_quality():
    """The YDLIDAR 4ROS (lidar_type 0, TOF, intensity false) reports the SDK's
    Node_Default_Quality, 10, at each return and 0 where there is none; the record cites
    the SDK and driver lines that establish it."""
    doc = load(spec_registry.by_id()["rosmaster_x3_plus"])
    params = {p["name"]: p["value"] for p in doc["parameters"]}
    assert params["/ydlidar_lidar_publisher/lidar_type"] == 0
    assert params["/ydlidar_lidar_publisher/intensity"] is False
    [lid] = doc["sensors"]["lidars"]
    it = lid["intensity"]
    assert (it["valid"], it["invalid"], it["basis"]) == (10.0, 0.0, "estimate")
    cited = " ".join(it["source"])
    for ref in ("ydlidar_driver.cpp#L1207", "ydlidar_protocol.h#L137", "CYdLidar.cpp#L681",
                "ydlidar_ros_driver.cpp#L213-L218"):
        assert ref in cited, ref


# ------------------------------------------------------------------ appearance


def test_stl_splits_are_lossless():
    """Every `<x>.STL.part<k>.stl` concatenates back to the official STL's triangles."""
    import struct
    parts: dict[str, list[str]] = {}
    for rel in manifest():
        m = re.match(r"([^/]+)/derived_meshes/(.+\.stl)\.part(\d+)\.stl$", rel, re.I)
        if m:
            parts.setdefault(f"{m.group(1)}/{m.group(2)}", []).append(rel)
    assert parts
    for src, rels in parts.items():
        rels.sort(key=lambda r: int(re.search(r"part(\d+)\.stl$", r).group(1)))
        data = (SPECS / src).read_bytes()
        body = b"".join((SPECS / r).read_bytes()[84:] for r in rels)
        assert body == data[84:], src
        assert sum(struct.unpack("<I", (SPECS / r).read_bytes()[80:84])[0] for r in rels) == \
            struct.unpack("<I", data[80:84])[0]


def _visual_mesh_files(model_path: Path) -> set[str]:
    root = ET.parse(model_path).getroot()
    files = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    classes = {}
    for d in root.iter("default"):
        g = d.find("geom")
        if d.get("class") and g is not None:
            classes[d.get("class")] = g.get("group")
    out = set()
    for g in root.iter("geom"):
        if g.get("mesh") and (g.get("group") == "2" or classes.get(g.get("class")) == "2"):
            out.add(files[g.get("mesh")])
    return out


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_visuals_are_official_visual_meshes(robot):
    """Visual geoms show the URDF's (or official MJCF's) visual meshes, or files derived
    from exactly those, never a collision-only mesh."""
    doc = load(robot)
    urdf = ET.parse(ROOT / robot.urdf).getroot()
    vis, col = ({_in_folder(mesh.get("filename")) for link in urdf.iter("link")
                 for mesh in link.findall(f"{kind}/geometry/mesh")} for kind in ("visual", "collision"))
    only_col = col - vis
    for f in _visual_mesh_files(SPECS / robot.id / doc["model"]["mjcf"]):
        base = re.sub(r"^derived_meshes/", "", f)
        base = re.sub(r"(\.m\d+\.obj|\.part\d+\.stl)$", "", base)
        assert base not in only_col, f"visual geom uses collision-only mesh {f}"
        assert "/collision/" not in f, f"visual geom uses a collision mesh file {f}"
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / doc["model"]["mjcf"]))
    shapes = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)
              if model.geom_group[g] == 2 and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH]
    assert not shapes, f"visual geoms that show no official mesh, on bodies {sorted(set(shapes))}"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_collada_visuals_keep_their_materials(robot):
    """A COLLADA visual is shown as its per-material OBJ parts with each material's own
    colour and texture (from the derived .mtl)."""
    sys.path.insert(0, str(SPECS / "tools" / "models"))
    from _visual import dae_parts
    doc = load(robot)
    root = ET.parse(SPECS / robot.id / doc["model"]["mjcf"]).getroot()
    meshes = {m.get("name"): m.get("file", "") for m in root.iter("mesh")}
    mats = {m.get("name"): m for m in root.iter("material")}
    texs = {t.get("name"): t.get("file") for t in root.iter("texture")}
    used = {(meshes[g.get("mesh")], g.get("material")) for g in root.iter("geom")
            if g.get("mesh") and meshes[g.get("mesh")].endswith(".obj")}
    daes = sorted({re.sub(r"\.m\d+\.obj$", "", f)[len("derived_meshes/"):] for f, _ in used})
    if not any(f.endswith(".dae") for f in _urdf_meshes(robot)):
        assert not used
        return
    assert daes, "COLLADA visuals must use the derived per-material OBJ parts"
    for dae in daes:
        for p in dae_parts(SPECS / robot.id, dae):
            hits = [mat for f, mat in used if f == p["obj"]]
            assert hits, p["obj"]
            for mat in hits:
                el = mats[mat]
                rgba = [float(v) for v in el.get("rgba", "1 1 1 1").split()]
                assert np.allclose(rgba, p["rgba"], atol=1e-5), (mat, rgba, p["rgba"])
                if p["texture"]:
                    assert texs[el.get("texture")] == p["texture"]


# ------------------------------------------------------------------ derived models


def _stage(src: Path, dst: Path) -> None:
    """Copy the robot folder's own files (a generator rewrites model.xml in place) and hard-link
    the fetched meshes below it (read only), copying where a link is impossible."""
    dst.mkdir(parents=True)
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / p.name)
    for p in src.rglob("*"):
        if p.is_file() and p.parent != src:
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, q)
            except OSError:
                shutil.copy2(p, q)


#: Generators that print the model instead of writing model.xml.
TO_STDOUT = {"myagv"}
#: Third-party modules a generator needs beyond the standard library.
GENERATOR_NEEDS = {"rosmaster_x3_plus": ("mujoco",), "ainex": ("yaml",),
                   "so101": ("numpy", "scipy")}


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_derived_model_is_reproducible(robot, tmp_path):
    """A derived model.xml is a reproducible conversion: its generator in tools/models/
    regenerates it byte for byte from the files in the robot folder (robot specification §1)."""
    if load(robot)["model"]["mjcf"] != "model.xml":
        pytest.skip("no derived model")
    for mod in GENERATOR_NEEDS.get(robot.id, ()):
        pytest.importorskip(mod)
    root = tmp_path / "robots_specs"
    shutil.copytree(SPECS / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    _stage(SPECS / robot.id, root / robot.id)
    run = subprocess.run([sys.executable, str(root / "tools" / "models" / f"{robot.id}.py")],
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    produced = run.stdout if robot.id in TO_STDOUT else (root / robot.id / "model.xml").read_text()
    assert produced == (SPECS / robot.id / "model.xml").read_text(), \
        f"tools/models/{robot.id}.py does not reproduce {robot.id}/model.xml"


@pytest.mark.parametrize("robot", ROBOTS, ids=lambda r: r.id)
def test_one_camera_boot_concept(robot):
    """Every camera boot is the `camera_boot` map, with its rows marked: myAGV (usb_cam,
    approved community), reBot B601-RS (the D405, approved community), SO-101 (usb_cam,
    approved community), ROSMASTER X3 PLUS
    (the arm camera, manufacturer); no record keeps camera_boot_authority or the camera
    launch in its boot."""
    doc = load(robot)
    assert "camera_boot_authority" not in doc
    want = {"myagv": "approved_community", "rebot_b601_rs": "approved_community",
            "so101": "approved_community", "rosmaster_x3_plus": "manufacturer"}
    if robot.id not in want:
        assert "camera_boot" not in doc
        return
    assert doc["camera_boot"]["authority"] == want[robot.id]
    nodes = [n for n in doc["nodes"] if n.get("camera_boot")]
    assert nodes and not any(n.get("package") in " ".join(doc["boot"]["commands"]) for n in nodes)


def _self_contacts(model, data, **qpos):
    """The pairs of the robot's own bodies touching with the joints at these angles (rad), the
    others at `home`."""
    import mujoco

    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for joint, q in qpos.items():
        data.qpos[model.joint(joint).qposadr[0]] = q
    mujoco.mj_forward(model, data)
    return {tuple(sorted(model.body(b).name for b in model.geom_bodyid[c.geom]))
            for c in data.contact[:data.ncon] if c.dist < 0}


@pytest.mark.parametrize("robot", ROBOTS)
def test_no_link_touches_another_at_home(robot):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SPECS / robot.id / load(robot)["model"]["mjcf"]))
    assert not _self_contacts(model, mujoco.MjData(model))


def test_rosmaster_arm_stops_at_its_own_body():
    """Its arm and gripper collide with the chassis, mast and lidar, and not with themselves over
    the gripper's travel (import.md A2, A4)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SPECS / "rosmaster_x3_plus" / "model.xml"))
    data = mujoco.MjData(model)
    linkage = {"rlink_joint2": -1, "rlink_joint3": 1, "llink_joint1": -1, "llink_joint2": 1,
               "llink_joint3": -1}
    for i in range(16):
        grip = -1.54 * i / 15
        angles = {"grip_joint": grip, **{j: k * grip for j, k in linkage.items()}}
        assert not _self_contacts(model, data, **angles), grip
    # folded back onto the deck and the mast
    hit = _self_contacts(model, data, arm_joint2=1.57, arm_joint3=1.57, arm_joint4=0.0)
    assert any("base_link" in pair for pair in hit), hit


def test_rebot_link5_stops_at_link2():
    """The one body pair Seeed's scene excludes whose real parts can meet (import.md A4)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SPECS / "rebot_b601_rs" / "model.xml"))
    data = mujoco.MjData(model)
    folded = _self_contacts(model, data, joint3=0.13, joint4=-0.65)
    assert ("link2", "link5") in folded, folded
    assert ("link2", "link5") not in _self_contacts(model, data, joint3=1.2, joint4=-0.65)


#: the AiNex's right hand on the URDF's axis: closed and open (rad); the left hand is its mirror
AINEX_HAND = {"closed": -0.61, "open": 1.44}


@pytest.mark.parametrize("side, sign", [("r", 1), ("l", -1)])
def test_ainex_finger_stops_at_the_hands_own_angles(side, sign):
    """Driven to the ends of the joint's range, the moving finger stops at the hand's own angles
    (ainex.md, Hands; import.md, adaptation 9), and leaves them again."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SPECS / "ainex" / "model.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    model.opt.gravity[:] = 0
    for command, stop in ((-2.09, "closed"), (2.09, "open"), (-2.09, "closed")):
        data.ctrl[model.actuator(f"{side}_gripper").id] = sign * command
        mujoco.mj_step(model, data, nstep=round(2.0 / model.opt.timestep))
        angle = data.joint(f"{side}_gripper").qpos[0]
        assert sign * angle == pytest.approx(AINEX_HAND[stop], abs=0.01), (side, stop)


@pytest.mark.parametrize("link", ["r_el_yaw_link", "r_gripper_link", "l_el_yaw_link",
                                  "l_gripper_link"])
def test_ainex_hand_pieces_follow_the_mesh(link):
    """No point of a hand's mesh is more than 1 mm outside its collision pieces, and the room
    between the fingers is outside all of them (import.md, adaptation 9)."""
    import mujoco
    spatial = pytest.importorskip("scipy.spatial")

    model = mujoco.MjModel.from_xml_path(str(SPECS / "ainex" / "model.xml"))
    points = {}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == model.body(link).id:
            i, R = model.geom_dataid[g], np.zeros(9)
            mujoco.mju_quat2Mat(R, model.geom_quat[g])
            v = model.mesh_vert[model.mesh_vertadr[i]:][:model.mesh_vertnum[i]]
            points[g] = v @ R.reshape(3, 3).T + model.geom_pos[g]
    solid = [g for g in points if model.geom_contype[g]]
    (drawn,) = set(points) - set(solid)
    hulls = [spatial.ConvexHull(points[g]).equations for g in solid]

    def outside(p):
        return np.min([(p @ h[:, :3].T + h[:, 3]).max(axis=1) for h in hulls], axis=0)

    assert outside(points[drawn]).max() < 0.001
    if link.endswith("el_yaw_link"):
        # where a 23 mm stick lies across the hand
        side = -1 if link.startswith("r_") else 1
        x, a = np.meshgrid(np.linspace(-0.03, 0.03, 31), np.linspace(0, 2 * np.pi, 24))
        ring = np.stack([x, side * 0.1257 + 0.0115 * np.cos(a), -0.0169 + 0.0115 * np.sin(a)], -1)
        assert outside(ring.reshape(-1, 3)).min() > -0.0005


def test_ainex_action_groups_move_the_hands_as_they_say():
    """The estimated groups that pick up open a hand, close it and keep it closed until the init
    pose; every other gripper angle opens the hand to let go."""
    doc = yaml.safe_load((SPECS / "ainex" / "action_groups.yml").read_text())
    picks_up = {"move_up", "crawl_left", "crawl_right"}
    seen = set()
    for name, group in doc["groups"].items():
        for joint, sign in (("r_gripper", 1), ("l_gripper", -1)):
            angles = [sign * f["offsets_rad"][joint] for f in group["frames"]
                      if joint in f["offsets_rad"]]
            if not angles:
                continue
            seen.add(name)
            assert all(AINEX_HAND["closed"] <= a <= AINEX_HAND["open"] for a in angles), name
            closing = [a < 0 for a in angles]
            assert closing == ([False, True, True, True] if name in picks_up
                               else [False] * len(angles)), (name, joint, angles)
    assert picks_up < seen
