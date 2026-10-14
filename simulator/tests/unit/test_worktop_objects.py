"""The worktop objects (spec §2.3 *Worktop objects*): the six objects the specification
names, at the reference's poses, the engine's own models with nothing of the reference's
task on them, the clearing of the working area, and the staging's way in and out of a
spec."""

import math
import re

import mujoco
import numpy as np
import pytest

import worktop_objects as wo
from conftest import SIM

pytestmark = pytest.mark.skipif(bool(wo.missing_assets()),
                                reason="the worktop objects' models are missing (run.sh setup)")


def spec_objects() -> list:
    """The bullet list under "The six objects are:" in the simulator specification (§2.3)."""
    text = (SIM / "high_level_spec.md").read_text()
    block = text.split("The six objects are:", 1)[1]
    names = []
    for line in block.splitlines()[1:]:
        m = re.match(r"\s*\*\s+(\w+)\s*$", line)
        if m:
            names.append(m.group(1))
        elif names and line.strip():
            break
    return names


def test_the_objects_are_the_specifications_six():
    assert len(spec_objects()) == 6
    assert list(wo.OBJECTS) == spec_objects()
    assert set(wo.BODIES) == set(wo.OBJECTS) and set(wo.REF_POSES) == set(wo.OBJECTS)


def test_poses_are_the_references_in_the_robot_frame():
    frame, yaw = wo.frame_of((1.0, 2.0), 0.9, math.pi / 2)
    assert frame == [1.0, 2.0, 0.904]
    p = wo.poses(frame, yaw)
    assert set(p) == set(wo.OBJECTS)
    # REF's apple at (0.30, 0.10) and plate at (0.226, -0.226) in the base frame, turned by
    # 90 degrees; every body origin (its collision geometry's bottom) LIFT above the top face
    assert np.allclose(p["apple"][0], [1.0 - 0.10, 2.0 + 0.30, 0.9 + wo.LIFT])
    assert np.allclose(p["plate"][0], [1.0 + 0.226, 2.0 + 0.226, 0.9 + wo.LIFT])
    assert all(abs(pos[2] - (0.9 + wo.LIFT)) < 1e-12 for pos, _ in p.values())
    assert np.allclose(p["apple"][1], [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
    # the egg stands at REF's banana pose, with its own 0.785 rad on top of the frame's
    # heading; the tomato at REF's lemon pose
    w, _, _, z = p["egg"][1]
    assert abs(2 * math.atan2(z, w) - (math.pi / 2 + 0.785)) < 1e-12
    assert np.allclose(p["egg"][0][:2], [1.0 - 0.156, 2.0 + 0.156])
    assert np.allclose(p["tomato"][0][:2], [1.0 + 0.26, 2.0 + 0.07])


def scene():
    return mujoco.MjSpec.from_string("""<mujoco><worldbody>
      <geom name="floor" type="plane" size="5 5 .1"/>
      <body name="table"><geom type="box" size="0.6 0.6 0.375" pos="0 0 0.375"/></body>
      <body name="near" pos="0.5 0 0.8"><freejoint name="near_j"/>
        <geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      <body name="far" pos="0.6 0 0.8"><freejoint/>
        <geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      <body name="high" pos="0 0.2 1.3"><freejoint/>
        <geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      <body name="tray" pos="-0.7 0 0.8"><freejoint/>
        <geom type="box" size="0.05 0.05 0.01" mass="0.1"/>
        <body name="on_tray" pos="0.2 0 0.03"><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body>
      </body>
      <body name="robot_base" pos="0 -0.2 0.8"><freejoint/>
        <geom type="box" size="0.03 0.03 0.03" mass="0.1"/></body>
      </worldbody></mujoco>""")


def compiled(spec):
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_clearing_takes_the_references_working_area():
    m, d = compiled(scene())
    frame, yaw = wo.frame_of((0.0, 0.0), 0.75, 0.0)
    robot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
    cleared = wo.plan_clear(m, d, frame, yaw, keep={robot})
    # within 0.55 m (near, the tray by its child at 0.5 m), not beyond it (far), not
    # above the band (high), never a robot; a child goes with its parent
    assert cleared == ["near", "tray"]


def test_apply_and_undo_leave_the_spec_as_it_was():
    spec = scene()
    m0, d0 = compiled(spec)
    frame, yaw = wo.frame_of((0.0, 0.0), 0.75, 0.3)
    st = wo.Staging(frame, yaw, ["near", "tray"])
    st.capture(m0, d0)
    st.apply(spec)
    m1, d1 = compiled(spec)
    # six free objects added, each its body and the engine model's bodies inside it; two
    # cleared objects lost their free joints
    staged = wo.staged_bodies(m1)
    assert set(staged.values()) == set(wo.OBJECTS)
    assert m1.nq == m0.nq + 6 * 7 - 2 * 7
    assert m1.nbody == m0.nbody + len(staged)
    for name, (pos, quat) in st.poses().items():
        b = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, wo.BODIES[name])
        assert m1.body_jntnum[b] == 1 and m1.jnt_type[m1.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        assert np.allclose(d1.xpos[b], pos, atol=1e-12) and np.allclose(d1.xquat[b], quat, atol=1e-12)
        # its collision geometry is the engine model's, on the bodies inside it
        assert any(staged.get(int(m1.geom_bodyid[g])) == name and
                   (m1.geom_contype[g] or m1.geom_conaffinity[g]) for g in range(m1.ngeom)), name
    b = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, "near")
    assert abs(d1.xpos[b][2] - (0.8 - wo.SUNK_DEPTH)) < 1e-9
    st.undo(spec)
    m2, d2 = compiled(spec)
    assert (m2.nq, m2.nbody, m2.ngeom, m2.nmesh, m2.ntex, m2.nmat) == \
        (m0.nq, m0.nbody, m0.ngeom, m0.nmesh, m0.ntex, m0.nmat)
    assert np.array_equal(m2.body_pos, m0.body_pos)
    j = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_JOINT, "near_j")
    assert j >= 0 and m2.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    # the cleared objects' state comes back as captured
    d0.qvel[:] = 0
    a = m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "near_j")]
    st.restore_state(m2, d2)
    b = m2.jnt_qposadr[j]
    assert np.array_equal(d2.qpos[b:b + 7], d0.qpos[a:a + 7])


def test_missing_models_are_refused_naming_setup(monkeypatch, tmp_path):
    """An engine assets tree without the six models (each engine's `run.sh setup` installs
    them): staging is refused, naming `run.sh setup`, and `worktop_objects.py check` fails."""
    monkeypatch.setenv("MLSPACES_ASSETS_DIR", str(tmp_path))
    monkeypatch.setenv("ROBOCASA_ASSETS_DIR", str(tmp_path))
    st = wo.Staging([0, 0, 0.754], 0.0, [])
    with pytest.raises(wo.AssetsMissing, match="run.sh setup"):
        st.apply(scene())
    for engine in wo.MODELS:
        assert len(wo.missing_assets(engine)) == 6
        assert wo.main(["check", engine]) == 1


def contact(m, geoms) -> list:
    """The contact settings of these geoms, sorted (geom names differ once attached)."""
    return sorted((int(m.geom_condim[g]), *np.round(m.geom_friction[g], 9),
                   *np.round(m.geom_solref[g], 9), *np.round(m.geom_solimp[g], 9),
                   int(m.geom_priority[g])) for g in geoms)


def engine_apple() -> mujoco.MjModel:
    """The engine's own apple, as the engine builds it: MolmoSpaces' THOR prefab file;
    RoboCasa's registry object (`MJCFObject` with its category's settings)."""
    path = wo.model_path("apple")
    if wo.engine() == "molmospaces":
        return mujoco.MjModel.from_xml_path(str(path))
    from robocasa.models.objects import kitchen_object_utils
    from robocasa.models.objects.objects import MJCFObject
    from robosuite.models.arenas import EmptyArena
    from robosuite.models.tasks import ManipulationTask

    import scenes

    scenes.point_robocasa_assets()
    cat = kitchen_object_utils.OBJ_CATEGORIES["apple"]["objaverse"]
    kwargs = cat.get_mjcf_kwargs() if hasattr(cat, "get_mjcf_kwargs") else {
        k: v for k, v in cat.items() if k in ("scale", "solimp", "solref", "density",
                                              "friction", "priority")}
    obj = MJCFObject(name="apple", mjcf_path=str(path), **kwargs)
    task = ManipulationTask(mujoco_arena=EmptyArena(), mujoco_robots=[], mujoco_objects=[obj])
    return mujoco.MjModel.from_xml_string(task.get_xml())


def test_the_apple_has_the_engines_own_contact_settings():
    """Spec §2.3: the objects are the engine's own; nothing of the reference's task comes
    with them -- not the contact tuning its apple had for a gripper's hold."""
    spec = scene()
    wo.Staging(*wo.frame_of((0.0, 0.0), 0.75, 0.0)).add_objects(spec)
    m, _ = compiled(spec)
    staged = wo.staged_bodies(m)
    mine = [g for g in range(m.ngeom) if staged.get(int(m.geom_bodyid[g])) == "apple"
            and (m.geom_contype[g] or m.geom_conaffinity[g])]
    own = engine_apple()
    theirs = [g for g in range(own.ngeom) if own.geom_bodyid[g] != 0
              and (own.geom_contype[g] or own.geom_conaffinity[g])]
    assert mine and contact(m, mine) == contact(own, theirs)
