"""Adding and removing robots keeps time, poses, velocities and controls of everything that
survives; robots collide with each other; the physics loop keeps real time."""

import time

import mujoco
import numpy as np
import pytest

import placement
import registry
import robot_model
import scenes
import worktop_objects
import world as world_mod
from world import Instance, World

#: the worktop robot of the robot specification
ARM = "rebot_b601_rs"


def make_world(with_object=False):
    spec = mujoco.MjSpec.from_string(scenes.TEST_SCENE_XML)
    if with_object:
        b = spec.worldbody.add_body(name="cup", pos=[-1.0, 1.0, 0.05])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.04], mass=0.2)
    w = World(scenes.Scene("molmospaces", "test", "1", spec))
    return w, placement.SceneSurfaces(w.model, w.data)


def spawn(w, s, rid, where):
    r = registry.get(rid)
    rm = robot_model.load(r)
    pl = placement.place(w, s, rm, where, r.mobile, rid + "/")
    inst = Instance(rid, rm, rid + "/", where, pl.xyz, pl.yaw)
    w.add(inst, staging=pl.staging)
    return inst


def free_state(w, body):
    b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, body)
    j = w.model.body_jntadr[b]
    if w.model.body_jntnum[b] == 0:
        return None
    a, v = w.model.jnt_qposadr[j], w.model.jnt_dofadr[j]
    return w.data.qpos[a:a + 7].copy(), w.data.qvel[v:v + 6].copy()


def world_with_loose_objects():
    """The test scene with loose objects: two on the worktop (to be cleared by an arm
    there) and one far away on the floor."""
    spec = mujoco.MjSpec.from_string(scenes.TEST_SCENE_XML)
    for name, pos in (("mug", [1.55, 0.05, 0.80]), ("can", [1.35, -0.15, 0.80]),
                      ("cup", [-1.0, 1.0, 0.05])):
        b = spec.worldbody.add_body(name=name, pos=pos)
        b.add_freejoint(name=name + "_free")
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.04], mass=0.2)
    w = World(scenes.Scene("molmospaces", "test", "1", spec))
    for _ in range(200):
        mujoco.mj_step(w.model, w.data)
    return w, placement.SceneSurfaces(w.model, w.data)


def robot_state(w, prefix):
    """Every joint's full qpos and qvel of the robot (free joints included)."""
    q, v = [], []
    for j in range(w.model.njnt):
        if w.model.joint(j).name.startswith(prefix):
            a, d = w.model.jnt_qposadr[j], w.model.jnt_dofadr[j]
            nq = {0: 7, 1: 4}.get(int(w.model.jnt_type[j]), 1)
            q.append(w.data.qpos[a:a + nq].copy())
            v.append(w.data.qvel[d:d + (nq - 1 if nq > 1 else 1)].copy())
    return np.concatenate(q), np.concatenate(v)


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def add_to_world(w, build):
    """Edit the live world's spec (`build(worldbody)`) and recompile, keeping its state."""
    with w.lock:
        build(w.spec.worldbody)
        m, d = w.spec.recompile(w.model, w.data)
        mujoco.mj_forward(m, d)
        w._swap(m, d)


def displaced_world():
    """The test scene as `start` leaves it -- its six worktop objects staged at their
    staging spot, the loose objects there cleared -- then a fixed post on that spot, so no
    arm fits at the scene's objects any more, and a loose jar that has since come to stand
    behind the spot the arm takes instead (so it is cleared for that arm)."""
    w, s = world_with_loose_objects()
    rm = robot_model.load(registry.get(ARM))
    staging = placement.stage_objects(w, s)
    w.stage_scene(staging)
    add_to_world(w, lambda wb: wb.add_body(name="post", pos=[*map(float, staging.frame_pos[:2]),
                                                             0.85])
                 .add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.09]))
    away = placement.place(w, s, rm, "worktop", False, ARM + "/")
    assert not away.at_scene_objects
    behind = away.xyz[:2] - 0.2 * np.array([np.cos(away.yaw), np.sin(away.yaw)])

    def jar(wb):
        b = wb.add_body(name="jar", pos=[*map(float, behind), 0.80])
        b.add_freejoint(name="jar_free")
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.04], mass=0.2)

    add_to_world(w, jar)
    for _ in range(200):
        mujoco.mj_step(w.model, w.data)
    return w, s, staging


def test_arm_away_from_the_scene_objects_takes_them_and_puts_them_back():
    """Spec §2.3 *Arms and the objects*, §5 Lifecycle: an arm that does not fit where the
    scene's objects are stands at the first of the reference survey's spots where it fits,
    the six objects staged around it and the loose objects there cleared; removing it puts
    the six back where the scene staged them and returns what was cleared for it with the
    pose and velocity it had when cleared, while the other robots and scene objects keep
    their state bit for bit."""
    w, s, scene = displaced_world()
    scene_poses = scene.poses()
    agv = spawn(w, s, "myagv", "floor")
    # another robot operating, a scene object sliding, the jar nudged: all of it moving
    for name, a in w.robot_elements(agv, mujoco.mjtObj.mjOBJ_ACTUATOR):
        w.data.ctrl[a] = 3.0
    b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, "cup")
    w.data.qvel[w.model.jnt_dofadr[w.model.body_jntadr[b]]] = 0.2
    for _ in range(100):
        mujoco.mj_step(w.model, w.data)
    b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, "jar")
    w.data.qvel[w.model.jnt_dofadr[w.model.body_jntadr[b]] + 1] = 0.01
    mujoco.mj_forward(w.model, w.data)
    t0, cup, jar, agv0 = w.data.time, free_state(w, "cup"), free_state(w, "jar"), \
        robot_state(w, "myagv/")
    nbody = w.model.nbody
    arm = spawn(w, s, ARM, "worktop")
    # not at the scene's spot: the arm brought the scene's objects along
    assert arm.staging is not None and arm.info.get("displaced_scene_objects")
    assert not np.allclose(arm.xyz[:2], scene.frame_pos[:2])
    for name, pos in object_poses(w).items():
        assert pos is not None and np.allclose(pos, arm.staging.poses()[name][0], atol=1e-6), name
    assert "jar" in arm.staging.cleared and not set(arm.staging.cleared) & set(scene.cleared), \
        arm.staging.cleared
    for name in arm.staging.cleared:
        b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert free_state(w, name) is None and w.data.xpos[b][2] < -49, name
    # nothing else was touched by the recompile
    assert w.data.time == t0 and same(free_state(w, "cup"), cup)
    assert same(robot_state(w, "myagv/"), agv0)
    for name, a in w.robot_elements(agv, mujoco.mjtObj.mjOBJ_ACTUATOR):
        assert w.data.ctrl[a] == 3.0
    for _ in range(50):
        mujoco.mj_step(w.model, w.data)
    t1, cup1, agv1 = w.data.time, free_state(w, "cup"), robot_state(w, "myagv/")
    w.remove(ARM)
    assert w.data.time == t1 and same(free_state(w, "cup"), cup1)
    assert same(robot_state(w, "myagv/"), agv1)
    # the six are back where the scene staged them; the scene's own clearing stays
    for name, pos in object_poses(w).items():
        assert pos is not None and np.allclose(pos, scene_poses[name][0], atol=1e-6), name
    for name in scene.cleared:
        assert free_state(w, name) is None, name
    # what was cleared for the arm is back as it was when cleared
    assert same(free_state(w, "jar"), jar) and w.model.nbody == nbody
    for _ in range(50):
        mujoco.mj_step(w.model, w.data)
    assert np.isfinite(w.data.qpos).all()


def test_a_failed_add_away_from_the_scene_objects_rolls_back_robot_and_staging():
    """A displaced arm whose model fails to compile in: robot, its staging and the scene's
    objects all stay as they were, and the next add works."""
    w, s, scene = displaced_world()
    r = registry.get(ARM)
    pl = placement.place(w, s, robot_model.load(r), "worktop", False, ARM + "/")
    assert pl.staging is not None and "jar" in pl.staging.cleared
    model, version, nbody = w.model, w.version, w.model.nbody
    jar = free_state(w, "jar")
    broken = robot_model.load(r)
    broken.spec.body(broken.root).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="nowhere")
    with pytest.raises(Exception):
        w.add(Instance(ARM, broken, ARM + "/", "worktop", pl.xyz, pl.yaw), staging=pl.staging)
    assert w.model is model and w.version == version and w.robots == {}
    # the spec is as it was: the next add (the same placement) succeeds and goes away cleanly
    st = worktop_objects.Staging(pl.staging.frame_pos, pl.staging.yaw, pl.staging.cleared)
    w.add(Instance(ARM, robot_model.load(r), ARM + "/", "worktop", pl.xyz, pl.yaw), staging=st)
    assert free_state(w, "jar") is None
    w.remove(ARM)
    assert w.model.nbody == nbody and same(free_state(w, "jar"), jar)
    for name, pos in object_poses(w).items():
        assert np.allclose(pos, scene.poses()[name][0], atol=1e-6), name


def test_a_failed_staging_rolls_back_robot_and_staging(monkeypatch):
    """A displaced arm whose staging cannot be applied (the objects' meshes missing): the
    robot, its staging and the scene's own objects all stay as they were, and the next add
    (the same placement) works and goes away cleanly."""
    w, s, scene = displaced_world()
    r = registry.get(ARM)
    rm = robot_model.load(r)
    pl = placement.place(w, s, rm, "worktop", r.mobile, ARM + "/")
    assert pl.staging is not None and "jar" in pl.staging.cleared
    model, nq, version = w.model, w.model.nq, w.version
    jar = free_state(w, "jar")
    monkeypatch.setattr(worktop_objects, "missing_assets", lambda: ["x"])
    with pytest.raises(worktop_objects.AssetsMissing):
        w.add(Instance(ARM, rm, ARM + "/", "worktop", pl.xyz, pl.yaw), staging=pl.staging)
    assert w.model is model and w.version == version and w.robots == {}
    monkeypatch.undo()
    st = worktop_objects.Staging(pl.staging.frame_pos, pl.staging.yaw, pl.staging.cleared)
    w.add(Instance(ARM, rm, ARM + "/", "worktop", pl.xyz, pl.yaw), staging=st)
    assert free_state(w, "jar") is None
    w.remove(ARM)
    assert w.model.nq == nq
    now = free_state(w, "jar")
    assert np.array_equal(now[0], jar[0]) and np.array_equal(now[1], jar[1])
    for name, pos in object_poses(w).items():
        assert np.allclose(pos, scene.poses()[name][0], atol=1e-6), name


def joint_state(w, prefix):
    out = {}
    for j in range(w.model.njnt):
        n = w.model.joint(j).name
        if n.startswith(prefix):
            a, v = w.model.jnt_qposadr[j], w.model.jnt_dofadr[j]
            out[n] = (float(w.data.qpos[a]), float(w.data.qvel[v]))
    return out


def test_add_and_remove_preserve_the_survivors_state():
    w, s = make_world(with_object=True)
    agv = spawn(w, s, "myagv", "floor")
    # a scene object has moved: pushed along and still sliding
    cup = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, "cup")
    ja = w.model.body_jntadr[cup]
    w.data.qpos[w.model.jnt_qposadr[ja]:w.model.jnt_qposadr[ja] + 3] = [-0.5, 1.5, 0.05]
    w.data.qvel[w.model.jnt_dofadr[ja]] = 0.3
    # the myAGV operating: wheels spinning, robot moving
    for name, a in w.robot_elements(agv, mujoco.mjtObj.mjOBJ_ACTUATOR):
        w.data.ctrl[a] = 4.0
    for _ in range(300):
        mujoco.mj_step(w.model, w.data)
    t0 = w.data.time
    before = joint_state(w, "myagv/")
    cup_before = (w.data.qpos[w.model.jnt_qposadr[ja]:w.model.jnt_qposadr[ja] + 7].copy(),
                  w.data.qvel[w.model.jnt_dofadr[ja]:w.model.jnt_dofadr[ja] + 6].copy())
    ctrl = {w.model.actuator(a).name: float(w.data.ctrl[a]) for a in range(w.model.nu)}
    arm = spawn(w, s, ARM, "worktop")
    assert w.data.time == t0
    after = joint_state(w, "myagv/")
    for k, v in before.items():
        assert after[k] == v, k
    cup = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, "cup")
    ja = w.model.body_jntadr[cup]
    assert np.array_equal(w.data.qpos[w.model.jnt_qposadr[ja]:w.model.jnt_qposadr[ja] + 7], cup_before[0])
    assert np.array_equal(w.data.qvel[w.model.jnt_dofadr[ja]:w.model.jnt_dofadr[ja] + 6], cup_before[1])
    for k, v in ctrl.items():
        a = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_ACTUATOR, k)
        assert w.data.ctrl[a] == v
    for _ in range(100):
        mujoco.mj_step(w.model, w.data)
    before = joint_state(w, "myagv/")
    t1 = w.data.time
    w.remove(ARM)
    assert w.data.time == t1 and joint_state(w, "myagv/") == before
    assert mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, ARM + "/base_link") < 0
    assert ARM not in w.robots and arm is not None


#: the error MuJoCo 3.3.1 raises now and then for a spec that is valid
SPURIOUS = "Error: mass and inertia of moving bodies must be larger than mjMINVAL"


def refuse_recompiles(monkeypatch, message, times):
    """MjSpec.recompile raising `message` the first `times` calls; the calls are counted."""
    real, calls = mujoco.MjSpec.recompile, []

    def recompile(spec, model, data):
        calls.append(1)
        if len(calls) <= times:
            raise ValueError(message)
        return real(spec, model, data)

    monkeypatch.setattr(mujoco.MjSpec, "recompile", recompile)
    return calls


def test_a_robot_spuriously_refused_is_attached_again(monkeypatch):
    """MuJoCo 3.3.1 now and then refuses a valid robot and takes it when it is attached again:
    the robot is added all the same, once, with its staging, and what was there keeps its state."""
    w, s, scene = displaced_world()
    t0, cup, jar, nbody = w.data.time, free_state(w, "cup"), free_state(w, "jar"), w.model.nbody
    calls = refuse_recompiles(monkeypatch, SPURIOUS, 1)
    arm = spawn(w, s, ARM, "worktop")
    assert len(calls) == 2 and list(w.robots) == [ARM]
    assert w.data.time == t0 and same(free_state(w, "cup"), cup)
    assert "jar" in arm.staging.cleared and free_state(w, "jar") is None
    for name, pos in object_poses(w).items():
        assert np.allclose(pos, arm.staging.poses()[name][0], atol=1e-6), name
    w.remove(ARM)
    assert w.model.nbody == nbody and same(free_state(w, "jar"), jar)
    for name, pos in object_poses(w).items():
        assert np.allclose(pos, scene.poses()[name][0], atol=1e-6), name


@pytest.mark.parametrize("message, tries", [(SPURIOUS, 3), ("Error: other", 1)])
def test_a_persistent_or_other_compile_error_is_raised(monkeypatch, message, tries):
    w, s = make_world()
    model = w.model
    calls = refuse_recompiles(monkeypatch, message, 99)
    with pytest.raises(ValueError, match=message):
        spawn(w, s, "myagv", "floor")
    assert len(calls) == tries and w.model is model and w.robots == {}


def test_new_robot_starts_at_home_at_rest():
    w, s = make_world()
    inst = spawn(w, s, ARM, "worktop")
    for name, q in inst.rm.home.items():
        j = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_JOINT, ARM + "/" + name)
        assert abs(w.data.qpos[w.model.jnt_qposadr[j]] - q) < 1e-12


def test_robots_collide_with_each_other():
    w, s = make_world()
    a = spawn(w, s, "myagv", "floor")
    b = spawn(w, s, "rosmaster_x3_plus", "floor")
    ga = [g for g in range(w.model.ngeom) if w.model.geom_bodyid[g] in w.robot_body_ids(a)
          and w.model.geom_contype[g]]
    gb = [g for g in range(w.model.ngeom) if w.model.geom_bodyid[g] in w.robot_body_ids(b)
          and w.model.geom_contype[g]]
    m = w.model
    pairs = lambda g1, g2: (m.geom_contype[g1] & m.geom_conaffinity[g2]) or \
        (m.geom_contype[g2] & m.geom_conaffinity[g1])
    assert any(pairs(x, y) for x in ga for y in gb)
    # ... while each keeps exactly its own model's self-collision
    rm = robot_model.load(registry.get("myagv"))
    alone = rm.spec.compile()
    self_pairs_alone = sum(1 for x in range(alone.ngeom) for y in range(alone.ngeom)
                           if (alone.geom_contype[x] & alone.geom_conaffinity[y]))
    own = [g for g in range(m.ngeom) if m.geom_bodyid[g] in w.robot_body_ids(a)]
    self_pairs = sum(1 for x in own for y in own if (m.geom_contype[x] & m.geom_conaffinity[y]))
    assert self_pairs == self_pairs_alone


def test_physics_loop_keeps_real_time():
    w, s = make_world()
    w.start()
    try:
        t0, s0 = time.monotonic(), w.data.time
        time.sleep(2.0)
        with w.lock:
            s1 = w.data.time
        rtf = (s1 - s0) / (time.monotonic() - t0)
        assert 0.9 < rtf < 1.1
        snap = w.snapshot()
        assert snap["version"] == w.version and snap["qpos"].shape == (w.model.nq,)
    finally:
        w.stop()


@pytest.mark.skipif(world_mod.SLEEP is None, reason="this MuJoCo has no island sleeping")
def test_resting_objects_sleep_and_robots_never_do():
    """Resting islands sleep (world._sleep_at_rest): a loose box at rest falls asleep, while
    a robot (actuated, so never allowed to sleep) stays awake and its commands act; a
    sleeping object whose state is set wakes and falls, and a recompile wakes every tree."""
    w, s = make_world(with_object=True)
    inst = spawn(w, s, ARM, "worktop")
    m, d = w.model, w.data
    assert m.opt.enableflags & int(world_mod.SLEEP)
    cup = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup")
    links = {int(m.body_treeid[b]) for b in range(m.nbody)
             if m.body(b).name.startswith(inst.prefix) and m.body_treeid[b] >= 0}
    assert links and all(m.tree_sleep_policy[t] == mujoco.mjtSleepPolicy.mjSLEEP_AUTO_NEVER
                         for t in links)
    mujoco.mj_step(m, d, nstep=int(2.0 / m.opt.timestep))
    assert d.tree_asleep[m.body_treeid[cup]] >= 0
    assert all(d.tree_asleep[t] < 0 for t in links)

    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, inst.prefix + "joint1")
    qa = m.jnt_qposadr[m.actuator_trnid[a][0]]
    q0 = float(d.qpos[qa])
    d.ctrl[a] = q0 + 0.2
    mujoco.mj_step(m, d, nstep=int(1.0 / m.opt.timestep))
    assert abs(float(d.qpos[qa]) - (q0 + 0.2)) < 0.02

    z = m.jnt_qposadr[m.body_jntadr[cup]] + 2
    rest = float(d.qpos[z])
    d.qpos[z] += 0.3
    mujoco.mj_step(m, d, nstep=int(1.0 / m.opt.timestep))
    assert abs(float(d.qpos[z]) - rest) < 0.005

    mujoco.mj_step(m, d, nstep=int(1.0 / m.opt.timestep))
    assert d.tree_asleep[m.body_treeid[cup]] >= 0
    add_to_world(w, lambda wb: wb.add_body(name="marker", pos=[0.0, -1.5, 0.05])
                 .add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.02]))
    assert (w.data.tree_asleep < 0).all()


def test_an_unpowered_actuator_applies_no_force_until_powered_again():
    """World.set_power (the control port's `power`: a servo whose torque is off): unpowered,
    an actuator applies no force and its joint moves only as the physics moves it, against
    the joint's own damping and friction -- the AiNex's head tilt, which its servo holds
    against gravity at home, nods down -- and it stays unpowered through a recompile
    (another robot added); powered again it has the gain and bias its model compiled and
    holds its joint where it is told.

    The head tilt has the URDF's leg/head dynamics (damping 0.02 N.m.s/rad, no friction;
    robots_specs/ainex/import.md), so gravity's 0.0044 N.m on the head turns it at about
    0.2 rad/s against that damping. An arm joint would not move: the URDF's arm friction
    (0.2 N.m) exceeds gravity's pull on every arm joint in any pose (at most 0.16 N.m, the
    shoulder pitch with the arm level), and a leg joint passes its load to the other leg."""
    w, s = make_world()
    spawn(w, s, "ainex", "floor")
    name = "ainex/head_tilt"
    act = lambda: mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    a = act()
    gain, bias = w.model.actuator_gainprm[a].copy(), w.model.actuator_biasprm[a].copy()
    j = w.model.actuator_trnid[a][0]
    qa, va = w.model.jnt_qposadr[j], w.model.jnt_dofadr[j]
    half_s = int(0.5 / w.model.opt.timestep)
    for _ in range(half_s):
        mujoco.mj_step(w.model, w.data)
    q0 = float(w.data.qpos[qa])
    assert abs(w.data.qfrc_actuator[va]) > 0.002      # the servo holds it against gravity
    w.set_power(name, False)
    assert not w.powered(name)
    for _ in range(2 * half_s):
        mujoco.mj_step(w.model, w.data)
    assert w.data.qfrc_actuator[va] == 0.0
    assert abs(w.data.qpos[qa] - q0) > 0.1             # limp: it nodded under gravity
    spawn(w, s, "myagv", "floor")                      # a recompile
    a = act()
    assert not np.any(w.model.actuator_gainprm[a]) and not np.any(w.model.actuator_biasprm[a])
    assert all(w.powered(w.model.actuator(i).name) for i in range(w.model.nu)
               if w.model.actuator(i).name.startswith("myagv/"))
    j = w.model.actuator_trnid[a][0]
    qa, va = w.model.jnt_qposadr[j], w.model.jnt_dofadr[j]
    q1 = float(w.data.qpos[qa])
    w.set_ctrl({name: q1})
    w.set_power(name, True)
    assert w.powered(name)
    assert np.array_equal(w.model.actuator_gainprm[a], gain)
    assert np.array_equal(w.model.actuator_biasprm[a], bias)
    for _ in range(half_s):
        mujoco.mj_step(w.model, w.data)
    assert abs(w.data.qpos[qa] - q1) < 0.02 and abs(w.data.qfrc_actuator[va]) > 0.002


def test_rtf_warning_when_physics_cannot_keep_up(capsys, monkeypatch):
    import world as world_mod

    monkeypatch.setattr(world_mod, "RTF_WINDOW_S", 1.0)
    w, s = make_world()
    logs = []
    w.log = logs.append
    real_step = mujoco.mj_step

    def slow_step(m, d, nstep=1):
        real_step(m, d, nstep=nstep)
        time.sleep(0.004 * nstep)   # 2 ms of physics per 4+ ms of wall time: RTF < 0.5

    monkeypatch.setattr(world_mod.mujoco, "mj_step", slow_step)
    t0 = time.time()
    w.start()
    try:
        time.sleep(2.5)
    finally:
        w.stop()
    assert any("real-time factor" in l and "below 0.90" in l for l in logs)
    # every completed window is kept, in wall time, for a check to know not to claim its
    # rates or bounds for the interval (spec §3 Timing)
    windows = list(w.rtf_windows)
    assert len(windows) >= 2
    for (s, e, r), nxt in zip(windows, windows[1:] + [None]):
        assert t0 - 0.5 <= s < e <= time.time() and 0.9 <= e - s <= 3.0 and r < 0.9
        if nxt is not None:
            assert abs(nxt[0] - e) < 1e-6


def test_a_held_simulation_does_not_burst_to_catch_up(monkeypatch):
    """A simulation held for a second loses that second, however fast its physics runs: the
    bare test scene could step it away in milliseconds (spec §3 Timing: a window in which
    execution did not keep up is one below 0.90, with its warning)."""
    import world as world_mod

    monkeypatch.setattr(world_mod, "RTF_WINDOW_S", 2.5)
    w, _ = make_world()
    logs = []
    w.log = logs.append
    jumps = []
    w.start()
    try:
        for _ in range(4):
            before = w.call(lambda: float(w.data.time))
            w.call(lambda: time.sleep(1.0))     # the physics thread held, as by SIGSTOP
            time.sleep(0.1)
            jumps.append(w.call(lambda: float(w.data.time)) - before)
            time.sleep(0.4)
    finally:
        w.stop()
    assert max(jumps) < 0.9                     # not the held second as well
    windows = list(w.rtf_windows)
    assert windows and all(r < 0.9 for _, _, r in windows)
    assert len([l for l in logs if "below 0.90" in l]) == len(windows)


def object_poses(w):
    out = {}
    for name in worktop_objects.OBJECTS:
        b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, f"task_{name}")
        out[name] = None if b < 0 else w.data.xpos[b].copy()
    return out


def test_scene_objects_exist_without_a_robot_and_survive_every_robot():
    """Staged at start, with no robot, at the first of the reference survey's spots, the six
    worktop objects are the scene's: an arm that fits where they are stands there and
    leaves them alone; and after any arm leaves they are where the scene staged them."""
    w, s = make_world()
    nbody = w.model.nbody
    staging = placement.stage_objects(w, s)
    first = s.spots()[0]
    assert np.allclose(staging.frame_pos[:2], first.xy) and staging.yaw == first.yaw
    assert abs(staging.frame_pos[2] - first.z - worktop_objects.FRAME_ABOVE_SURFACE) < 1e-12
    w.stage_scene(staging)
    assert w.model.nbody > nbody and w.scene_nbody == w.model.nbody and w.robots == {}
    poses = staging.poses()
    for name, pos in object_poses(w).items():
        assert pos is not None and np.allclose(pos, poses[name][0], atol=1e-6)
    # an arm placed at the scene's spot brings no objects of its own
    inst = spawn(w, s, ARM, "worktop")
    assert inst.staging is None and np.allclose(inst.xyz[:2], staging.frame_pos[:2])
    w.remove(ARM)
    for name, pos in object_poses(w).items():
        assert pos is not None and np.allclose(pos, poses[name][0], atol=0.02)


@pytest.mark.parametrize("rid", registry.ids())
def test_every_registry_robot_loads_as_one_body(rid):
    """Every robot is a single body (spec §2.3): its own model with one
    top body, starting from its `home` keyframe; no assembly machinery."""
    r = registry.get(rid)
    if registry.missing_files(r):
        pytest.skip(f"{rid}: required files are missing (run.sh setup)")
    assert not hasattr(robot_model, "ARM_PREFIX") and not hasattr(robot_model, "Component")
    assert "components" not in robot_model.RobotModel.__dataclass_fields__
    rm = robot_model.load(r)
    assert [b.name for b in rm.spec.worldbody.bodies] == [rm.root]
    assert rm.floating == r.mobile
    m = mujoco.MjSpec.from_file(str(robot_model.model_file(r))).compile()
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert key >= 0, f"{rid} has no home keyframe"
    mujoco.mj_resetDataKeyframe(m, d, key)
    # every hinge and slide joint is in the home pose (compared one by one: from MuJoCo
    # 3.12 a numpy joint type is never `in` a tuple of mjtJoint values, and the home pose
    # came out empty)
    moving = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
              or m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    assert moving and sorted(rm.home) == sorted(m.joint(j).name for j in moving)
    for j in moving:
        assert rm.home[m.joint(j).name] == d.qpos[m.jnt_qposadr[j]], m.joint(j).name


@pytest.mark.parametrize("rid", registry.ids())
def test_a_robot_keeps_its_masses_under_the_scene_s_inertia_groups(rid):
    """RoboCasa takes masses from geoms of group 0 alone, and MuJoCo 3.3.1 now and then judges
    an attached robot by that rule: the myAGV's rollers (group 3) had no mass and it was
    refused. A loaded robot carries the masses of its own model whatever the rule."""
    want = mujoco.MjSpec.from_file(str(robot_model.model_file(registry.get(rid)))).compile()
    spec = robot_model.load(registry.get(rid)).spec
    spec.compiler.inertiagrouprange = (0, 0)
    got = spec.compile()
    assert got.nbody == want.nbody
    for name in ("body_mass", "body_inertia", "body_ipos", "dof_M0"):
        assert np.allclose(getattr(got, name), getattr(want, name), rtol=1e-9, atol=1e-12), name


def test_shadows_are_sized_by_the_scene_not_by_parked_objects():
    import sensors

    w, _ = make_world()
    bare = w.scene_extent
    assert bare == pytest.approx(w.model.stat.extent)
    # an object parked SUNK_DEPTH under the floor inflates the composed world's extent
    w.spec.worldbody.add_body(name="parked", pos=[0, 0, -worktop_objects.SUNK_DEPTH]).add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0])
    inflated = w.spec.compile()
    assert inflated.stat.extent > 2 * bare
    clip = sensors.shadow_clip(inflated, w.scene_extent)
    assert clip == pytest.approx(bare * inflated.vis.map.shadowclip)
    assert sensors.shadow_clip(inflated, None) == pytest.approx(
        inflated.stat.extent * inflated.vis.map.shadowclip)


@pytest.mark.parametrize("speed", [np.nan, 1e40])
def test_a_broken_state_ends_the_physics_and_says_where(speed):
    """simulator/README.md, Timing: a step that sends a body off the scale stands as the
    physics computed it -- MuJoCo's own auto-reset, which would put time, every robot and
    every object back to their initial state, is off -- and nothing brings such a state back,
    so the loop stops, once, naming the body."""
    w, _ = make_world(with_object=True)
    assert w.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    said, told = [], []
    w.log, w.on_broken = said.append, told.append
    w.start()
    try:
        time.sleep(0.3)
        assert not told, "a sound state is not reported"

        def blow_up():
            w.data.qvel[w.model.joint(0).dofadr[0]] = speed
            return w.data.time

        before = w.call(blow_up)
        deadline = time.monotonic() + 5
        while not told and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)
    finally:
        w.stop()
    assert w.data.time >= before > 0                         # not reset to 0
    assert len(told) == 1 and "the physics broke down at simulated time" in told[0], told
    assert "the state of cup is no longer a number" in told[0]
    assert [m for m in said if m.startswith("error: ")] == [f"error: {told[0]}"]
