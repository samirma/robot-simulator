"""The robot registry is the robot specification's robot files, robots_specs/<id>.md, parsed
as they are now (robot specification §2)."""

import re

import registry


def test_every_robot_file_is_a_registry_entry():
    table = re.findall(r"^\| `([^`]+)` \|", registry.SPEC.read_text(), re.M)
    files = {p.stem for p in registry.SPECS.glob("*.md")} - {"high_level_spec", "SCHEMA"}
    assert set(registry.ids()) == set(table) == files
    assert set(registry.ids()) == {"myagv", "rebot_b601_rs", "so101", "ainex",
                                   "rosmaster_x3_plus"}
    for r in registry.robots():
        assert r.name in registry.SPEC.read_text(), r.id


def test_kinds_files_and_dialects():
    for r in registry.robots():
        assert r.kind in ("mobile_base", "arm", "humanoid", "mobile_manipulator"), r.id
        assert r.folder == f"robots_specs/{r.id}/"
        assert r.urdf and r.urdf.startswith(r.folder)
        assert r.ros_file in (f"{r.folder}ros.yml", f"{r.folder}ros2.yml")
    assert registry.get("rebot_b601_rs").dialect == "ros2"
    assert registry.get("so101").dialect == "ros2"
    assert registry.get("myagv").dialect == "ros1"
    r = registry.get("rebot_b601_rs")
    assert r.mjcf is None and r.model_path() == r.folder_path / "model.xml"


def test_robots_are_single_bodies():
    """No assembly of robots (simulator spec §2.3)."""
    for name in ("components", "wires", "mounting_transform"):
        assert not hasattr(registry, name), name
    for r in registry.robots():
        for name in ("composite", "base", "arm", "mounting", "mounting_transform"):
            assert not hasattr(r, name), (r.id, name)


def test_unknown_id_lists_every_accepted_id_with_its_name():
    try:
        registry.get("nope")
    except registry.RegistryError as exc:
        msg = str(exc)
    else:
        raise AssertionError("an unknown id must be refused")
    for r in registry.robots():
        assert r.id in msg and r.name in msg
    # no id but the robot files' is offered (no assembly of robots, spec §2.3)
    listed = msg.split("accepted ids:", 1)[1].splitlines()
    assert {line.split()[0] for line in listed if line.strip()} == set(registry.ids())


def test_required_files_present_after_setup():
    for r in registry.robots():
        assert registry.missing_files(r) == [], r.id


def test_missing_files_are_reported(tmp_path, monkeypatch):
    r = registry.get("myagv")
    monkeypatch.setattr(r, "urdf", "robots_specs/myagv/does_not_exist.urdf")
    assert "robots_specs/myagv/does_not_exist.urdf" in registry.missing_files(r)


def test_files_the_robot_file_names_are_required(tmp_path, monkeypatch):
    """The boot robot_descriptions and the AiNex's action groups, which the wire reads, are
    required like the URDF (robot specification §1: each robot file defines them)."""
    named = {r.id: set(r.named_files()) for r in registry.robots()}
    assert "robots_specs/rebot_b601_rs/boot/robot_description.urdf" in named["rebot_b601_rs"]
    assert "robots_specs/rosmaster_x3_plus/robot_description.urdf" in named["rosmaster_x3_plus"]
    assert "robots_specs/ainex/action_groups.yml" in named["ainex"]
    robots = registry.robots()
    monkeypatch.setattr(registry, "REPO_ROOT", tmp_path)      # a checkout holding none of them
    for r in robots:
        assert named[r.id] <= set(registry.missing_files(r)), r.id


def test_a_reference_in_an_xml_comment_is_not_required(tmp_path):
    """The myAGV URDF's commented-out base_footprint names urdf/myagv_all.dae: a comment is
    no reference, so that mesh is not a required file."""
    urdf = tmp_path / "r.urdf"
    urdf.write_text('<robot><!-- <mesh filename="gone.dae"/> -->'
                    '<link><visual><geometry><mesh filename="here.stl"/></geometry></visual>'
                    '</link></robot>')
    assert registry._urdf_files(urdf) == [tmp_path / "here.stl"]
    mjcf = tmp_path / "m.xml"
    mjcf.write_text('<mujoco><asset><!-- <mesh file="gone.stl"/> --><mesh file="a.stl"/>'
                    '</asset></mujoco>')
    assert registry._model_files(mjcf) == [tmp_path / "a.stl"]
    myagv = registry.get("myagv")
    assert not any("myagv_all" in str(p) for p in registry._urdf_files(myagv.path(myagv.urdf)))
