"""The table sets of `--objects` (spec §2.3 *Table sets*): what the objects are, that they stay
where they stand, and that they do what their task needs of them -- offered by a simulated hand
with a limited push, on a table with the contact settings of MolmoSpaces' own."""

import copy
import math
import re

import mujoco
import numpy as np
import pytest

import mjutil
import placement
import plug_latch
import registry
import robot_model
import scenes
import table_sets
import worktop_objects as wo
from conftest import SIM
from world import Instance, World

DT = 0.002
SETS = sorted(table_sets.SETS)
SLIDE, HINGE = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
#: the hand's joints: along u, v and up, and turning about v, u and up
AXES = (("u", (1, 0, 0), SLIDE), ("v", (0, 1, 0), SLIDE), ("z", (0, 0, 1), SLIDE),
        ("rv", (0, 1, 0), HINGE), ("ru", (1, 0, 0), HINGE), ("rz", (0, 0, 1), HINGE))


@pytest.fixture(autouse=True)
def six_again():
    yield
    wo.set_objects(None)


def table(name, hand=None, only=None, at=None):
    """The set's objects on a bare table (its area's corner at the origin); `hand`: (what it
    holds, its pose, its sideways stiffness N/m), a hand that takes hold with `grip`."""
    wo.set_engine("molmospaces")
    wo.set_objects(name)
    spec = mujoco.MjSpec.from_string(
        f'<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10"/>'
        '<worldbody><geom name="table" type="box" size="1 1 .02" pos=".7 .4 -.02" '
        'friction=".9 .9 .001" solref=".025 1" contype="8" conaffinity="15"/></worldbody></mujoco>')
    if only:
        wo.OBJECTS = tuple(only)
        wo.OBJECT_POSES.update(at or {})
    wo.Staging([0.0, 0.0, wo.FRAME_ABOVE_SURFACE], 0.0).add_objects(spec)
    if hand:
        held, pos, quat, stiffness = hand
        body = spec.worldbody.add_body(name="hand", pos=pos, quat=quat, gravcomp=1)
        for n, axis, kind in AXES:
            body.add_joint(name=n, type=kind, axis=axis, damping=25 if kind == SLIDE else 0.02,
                           armature=0 if kind == SLIDE else 2e-4)
            act = spec.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=stiffness if kind == SLIDE else 1.0)
            act.forcelimited = True
            act.forcerange = [-40, 40] if kind == SLIDE else [-2, 2]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.15,
                      contype=0, conaffinity=0)
        for eq, a, b in (("grip", "hand", held), ("held", "world", "task_phone/phone")):
            if spec.body(b) is None:
                continue
            e = spec.add_equality(name=eq, type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=a, name2=b)
            e.active = False
            e.solref = [0.006, 1]
    return spec.compile()


class Hand:
    """Drives the hand's targets; `latch` is stepped as the simulation steps it."""

    def __init__(self, model, data, latch=None):
        self.m, self.d, self.latch = model, data, latch
        self.act = [model.actuator(n).id for n, *_ in AXES]

    def branch(self, latch=False):
        d = mujoco.MjData(self.m)
        mujoco.mj_copyData(d, self.m, self.d)
        new = Hand(self.m, d, plug_latch.PlugLatch(self.m) if latch else None)
        if latch:
            new.latch.restore(self.m, d)
        return new

    def weld(self, name, a, b):
        """Hold body `b` as it is now, relative to body `a`."""
        m, d, eq = self.m, self.d, self.m.equality(name).id
        q, inv = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inv, d.body(a).xquat)
        mujoco.mju_mulQuat(q, inv, d.body(b).xquat)
        at = d.body(a).xmat.reshape(3, 3).T @ (d.body(b).xpos - d.body(a).xpos)
        m.eq_data[eq, :11] = [0, 0, 0, *at, *q, 1]
        d.eq_active[eq] = 1

    def step(self, seconds, until=lambda: False):
        for i in range(round(seconds / DT)):
            mujoco.mj_step(self.m, self.d)
            if self.latch and i % 3 == 0:
                self.latch.step(self.m, self.d)
            if until():
                return

    def go(self, target, seconds, push=None, until=lambda: False):
        """To joint targets (u, v, z, rv, ru, rz); `push` {joint index: most N}."""
        for k in range(6):
            most = (push or {}).get(k, 40 if k < 3 else 2)
            self.m.actuator_forcerange[self.act[k]] = [-most, most]
        start, target = self.d.ctrl[self.act].copy(), np.array(target, float)
        for k in range(n := round(seconds / 0.006)):
            self.d.ctrl[self.act] = start + (target - start) * (k + 1) / n
            self.step(0.006)
            if until():
                return


# ---------------------------------------------------------------- the sets


def test_the_sets_are_the_specifications():
    text = (SIM / "high_level_spec.md").read_text().split("* **Table sets.**", 1)[1]
    rows = re.findall(r"^  \| `([\w-]+)` \| (\w+) \| ([\d.]+, [\d.]+) \| (\w+) \| (\d+) g \|$",
                      text, re.M)
    ours = []
    for name, table_set in table_sets.SETS.items():
        for n, (build, place) in table_set["objects"].items():
            m = mujoco.MjSpec.from_string(build()).compile()
            ours.append((name, n, f"{place[0]:.3f}, {place[1]:.3f}",
                         "fixed" if n in table_set["fixed"] else "loose",
                         f"{1000 * m.body_subtreemass[0]:.0f}"))
    assert rows == ours


@pytest.mark.parametrize("name", SETS)
def test_everything_stands_still(name):
    m = table(name)
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, round(2 / DT))
    before = d.xpos.copy()
    mujoco.mj_step(m, d, round(20 / DT))
    moved = {m.body(b).name: float(np.linalg.norm(d.xpos[b] - before[b])) for b in range(m.nbody)}
    assert max(moved.values()) < 5e-4, {k: v for k, v in moved.items() if v >= 5e-4}
    assert not d.warning.number.any()


def test_a_set_needs_a_table_it_fits_on_and_places_for_its_arms():
    wo.set_engine("molmospaces")
    wo.set_objects("coffee")
    world = World(scenes.load("molmospaces", "test:1"))
    surfaces = placement.SceneSurfaces(world.model, copy.copy(world.data))
    with pytest.raises(placement.Refused, match=r"needs 1\.40 x 0\.84 m"):
        placement.stage_objects(world, surfaces)


# ---------------------------------------------------------------- coffee


def test_the_capsule_let_go_over_the_well_seats():
    """Let go 5 mm above the well's rim, 4 mm off its centre, level and tilted 5 and 10 deg."""
    m = table("coffee", only=("capsule_holder", "capsule"),
              at={"capsule_holder": (0.5, 0.4, 0.0), "capsule": (0.5, 0.6, 0.0)})
    seated, tries = 0, 0
    for tilt in (0, 5, 10):
        for i in range(10):
            d = mujoco.MjData(m)
            mujoco.mj_step(m, d, 100)
            holder, joint = d.body("task_capsule_holder"), d.joint("task_capsule_joint")
            rot, p, w, a = holder.xmat.reshape(3, 3).copy(), 0.628 * i, 2.4 * i, math.radians(tilt)
            well = holder.xpos + rot @ [0.001, 0, 0]
            joint.qpos[:3] = well + [0.004 * math.cos(p), 0.004 * math.sin(p),
                                     0.030 + 0.0205 * math.sin(a)]
            joint.qpos[3:] = [math.cos(a / 2), math.sin(a / 2) * math.cos(w),
                              math.sin(a / 2) * math.sin(w), 0]
            joint.qvel[:] = 0
            mujoco.mj_step(m, d, 750)
            off = d.body("task_capsule").xpos - (holder.xpos + rot @ [0.001, 0, 0.003])
            seated += np.linalg.norm(off) < 0.005 and \
                d.body("task_capsule").xmat[8] > math.cos(math.radians(10))
            tries += 1
    assert seated >= 0.9 * tries, (seated, tries)


@pytest.fixture(scope="module")
def machine():
    """The hand on the holder, and the machine's state with the lever locked."""
    u, v, _, a = table_sets.SETS["coffee"]["objects"]["capsule_holder"][1]
    z = table_sets.SETS["coffee"]["objects"]["capsule_holder"][1][2]
    m = table("coffee", hand=("task_capsule_holder", [u, v, z],
                              [math.cos(a / 2), 0, 0, math.sin(a / 2)], 1500))
    hand = Hand(m, mujoco.MjData(m))
    hand.step(1.0)
    hand.weld("grip", "hand", "task_capsule_holder")
    return hand


def _in_machine(d, body="task_capsule_holder"):
    at = d.body("task_coffee_machine")
    return at.xmat.reshape(3, 3).T @ (d.body(body).xpos - at.xpos)


def _lever(hand, degrees, newtons=6.0):
    """Turn the lever as a finger at its edge does, 83 mm from the axis, with at most `newtons`;
    let go for a second; its angle then (deg)."""
    joint = hand.d.joint("task_coffee_machine/lever")
    for _ in range(round(1.2 / DT)):
        most = newtons * 0.083
        joint.qfrc_applied[0] = np.clip(60 * (math.radians(degrees) - joint.qpos[0])
                                        - 0.3 * joint.qvel[0], -most, most)
        mujoco.mj_step(hand.m, hand.d)
    joint.qfrc_applied[0] = 0
    hand.step(1.0)
    return math.degrees(joint.qpos[0])


def test_the_lever_locks_the_holder_and_stays_where_it_is_put(machine):
    seat = _in_machine(machine.d)
    pulled = machine.branch()
    pulled.go([0.09, 0, 0, 0, 0, 0], 1.0, push={0: 15})
    assert _in_machine(pulled.d)[0] - seat[0] < 0.006
    up = machine.branch()
    assert _lever(up, 49) > 45
    outlet = _in_machine(up.d, "task_coffee_machine/outlet")
    assert np.allclose(outlet, [0.068, 0, 0.140], atol=1e-6)


@pytest.mark.parametrize("side,height", [(0, 0), (4, 0), (-4, 0), (0, 4), (0, -4), (2.8, -2.8)])
def test_the_holder_goes_in_when_offered_off_centre(machine, side, height):
    """Up to 4 mm off (mm), pushed with at most 3 N; the lever then locks it in, and it does not
    go in while the lever is locked."""
    seat = _in_machine(machine.d)
    out = machine.branch()
    _lever(out, 49)
    out.go([0.09, 0, 0, 0, 0, 0], 0.8)
    at = [side / 1000, height / 1000]
    out.go([0.075, *at, 0, 0, 0], 0.5)
    sag = height / 1000 - (_in_machine(out.d)[2] - seat[2])      # the hand gives a little
    at[1] += sag
    out.go([0.075, *at, 0, 0, 0], 0.4)
    shut = out.branch()
    _lever(shut, 0)
    shut.go([-0.001, *at, 0, 0, 0], 1.5, push={0: 3})
    assert _in_machine(shut.d)[0] - seat[0] > 0.02
    out.go([-0.001, *at, 0, 0, 0], 2.0, push={0: 3})
    assert _in_machine(out.d)[0] - seat[0] < 0.006
    assert abs(_lever(out, 0)) < 1.0


@pytest.mark.parametrize("ahead,side", [(64, 0), (68, 15), (68, -15), (90, 0)])
def test_the_cup_stands_under_the_outlet(machine, ahead, side):
    hand = machine.branch()
    at, joint = hand.d.body("task_coffee_machine"), hand.d.joint("task_paper_cup_joint")
    joint.qpos[:3] = at.xpos + at.xmat.reshape(3, 3) @ [ahead / 1000, side / 1000, 0.032]
    joint.qvel[:] = 0
    hand.step(3.0)
    assert hand.d.body("task_paper_cup").xmat[8] > 0.999
    assert np.linalg.norm(_in_machine(hand.d, "task_paper_cup")[:2] * 1000 - [ahead, side]) < 1


# ---------------------------------------------------------------- charge-phone

#: the fingers' middle behind the plug's front face (m)
BEHIND = 0.018
SEATED_TURN = math.radians(75)          # its 12 mm side up, as the leaning phone's port has it


@pytest.fixture(scope="module")
def plug():
    """The hand holding the plug 35 mm before the port, the cable behind it."""
    u, v = table_sets._PLUG
    base = np.array([u, v - table_sets.GRIP[2] / 2 + BEHIND, 0.0155])
    m = table("charge-phone", hand=("task_charger/plug", base, [1, 0, 0, 0], 500))
    hand = Hand(m, mujoco.MjData(m))
    hand.base = base
    hand.step(0.5)
    hand.weld("grip", "hand", "task_charger/plug")
    port = hand.d.body("task_phone/port").xpos.copy()
    hand.go([0, 0, 0.06, 0, 0, 0], 0.8)
    hand.go([*(port + [0, BEHIND + 0.035, 0] - base), SEATED_TURN, 0, 0], 2.0)
    hand.step(0.4)
    return hand


def _offer(plug, held, speed, off=(0, 0), turn=(0, 0), newtons=40):
    """Push the plug at the port at `speed` (m/s); `off` (mm) along the phone's short side and
    its thickness, `turn` (deg) about u and the vertical; the hand after it."""
    hand = plug.branch(latch=True)
    d = hand.d
    if held:
        hand.weld("held", "world", "task_phone/phone")
    rot = d.body("task_phone/phone").xmat.reshape(3, 3)
    start = d.body("task_phone/port").xpos + (rot[:, 0] * off[0] + rot[:, 2] * off[1]) / 1000 \
        + [0, BEHIND + 0.021, 0] - plug.base
    pose = [*start, SEATED_TURN, *np.radians(turn)]
    hand.go(pose, 0.6)
    hand.step(0.2)
    hand.go([pose[0], pose[1] - 0.06, *pose[2:]], 0.06 / speed, push={1: newtons},
            until=lambda: hand.latch.seated)
    hand.step(0.3)
    return hand


@pytest.mark.parametrize("speed", [0.05, 0.15, 0.3, 0.6])
def test_a_phone_standing_free_slides_away_from_the_plug(plug, speed):
    for off in ((0, 0), (1, -1), (-2, 0)):
        assert not _offer(plug, False, speed, off).latch.seated, off


@pytest.mark.parametrize("off,turn", [((0, 0), (0, 0)), ((5, 0), (0, 0)), ((-5, 0), (0, 0)),
                                      ((0, 5), (0, 0)), ((0, -5), (0, 0)), ((0, 0), (10, 0)),
                                      ((0, 0), (0, -10))])
def test_the_collar_leads_the_plug_into_a_held_phone(plug, off, turn):
    hand = _offer(plug, True, 0.05, off, turn)
    assert hand.latch.seated
    depth, side, angle, _ = hand.latch.fit(hand.d)
    assert depth > 0.0045 and side < 0.0015 and angle < 8


def test_it_takes_three_newtons_to_seat_the_plug_and_eight_to_pull_it_out(plug):
    assert not _offer(plug, True, 0.05, newtons=2.8).latch.seated
    hand = _offer(plug, True, 0.05, newtons=3.5)
    assert hand.latch.seated
    hand.d.eq_active[hand.m.equality("grip").id] = 0
    hand.go([0.2, 0, 0.2, 0, 0, 0], 0.5)
    for newtons, stays in ((5, True), (9, False)):
        pulled = hand.d.body("task_charger/plug").id
        for i in range(500):
            hand.d.xfrc_applied[pulled][1] = newtons * min(1, i / 250) * hand.latch.seated
            hand.step(DT)
            hand.latch.step(hand.m, hand.d)
        assert hand.latch.seated is stays, newtons


def test_the_so101_holds_the_plug_firmly_enough_to_seat_it():
    """The plug between the SO-101's fingertips, its arm where the task has it, the phone held:
    it takes at least 6 N (twice what seats it) before the plug has slipped 1 mm."""
    joints = [f"so101/{n}_joint" for n in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                           "wrist_flex", "wrist_roll")]
    pose = [-1.5124, 0.0818, 0.8968, -0.7503, 0.0149]
    wo.set_engine("molmospaces")
    wo.set_objects("charge-phone")
    spec = mujoco.MjSpec.from_string(
        f'<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10"/>'
        '<worldbody><geom name="table" type="box" size="1 1 .02" pos=".7 .4 -.02" '
        'friction=".9 .9 .001" solref=".025 1" contype="8" conaffinity="15"/></worldbody></mujoco>')
    wo.OBJECTS = ("stand", "phone")
    wo.Staging([0.0, 0.0, wo.FRAME_ABOVE_SURFACE], 0.0).add_objects(spec)
    charger = mujoco.MjSpec.from_string(table_sets.charger())
    plug = spec.worldbody.add_frame().attach_body(charger.body("plug"), "task_charger/", "")
    mjutil.spec_delete(spec, plug.joints[0])            # the cable's end; here it is free
    plug.add_freejoint(name="plug")
    rm = robot_model.load(registry.get("so101"))
    arm = rm.spec.copy()
    for g in arm.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = 2, 3
    spec.worldbody.add_frame(pos=[1.05, 0.42, 0], quat=[math.sqrt(0.5), 0, 0, math.sqrt(0.5)]) \
        .attach_body(arm.body(rm.root), "so101/", "")
    for name, body in (("held", "task_phone/phone"), ("offered", "task_charger/plug")):
        e = spec.add_equality(name=name, type=mujoco.mjtEq.mjEQ_WELD,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world", name2=body)
        e.active, e.solref = False, [0.006, 1]
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 300)

    port, rot = d.body("task_phone/port").xpos, d.body("task_phone/phone").xmat.reshape(3, 3)
    ahead = np.array([0.0, 1.0, 0.0])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([ahead, rot[:, 0], np.cross(ahead, rot[:, 0])])
                        .ravel())
    d.joint("plug").qpos[:] = [*(port + 0.016 * ahead), *quat]
    act = [m.actuator(j).id for j in joints]
    for j, q in zip([*joints, "so101/gripper_joint"], [*pose, 0.6]):
        d.joint(j).qpos[0] = d.ctrl[m.actuator(j).id] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    hand = Hand.__new__(Hand)
    hand.m, hand.d, hand.latch = m, d, None
    hand.weld("held", "world", "task_phone/phone")
    hand.weld("offered", "world", "task_charger/plug")
    for i in range(800):
        d.ctrl[m.actuator("so101/gripper_joint").id] = max(0.0, 0.6 - i / 1000)
        mujoco.mj_step(m, d)
    d.eq_active[m.equality("offered").id] = 0
    mujoco.mj_step(m, d, 300)

    gripper, body = m.body("so101/gripper_link").id, m.body("task_charger/plug").id
    dofs = [m.joint(j).dofadr[0] for j in joints]

    def in_hand():
        return d.xmat[gripper].reshape(3, 3).T @ (d.xpos[body] - d.xpos[gripper])

    start, seen, pushed = in_hand(), plug_latch.PlugLatch(m), 0.0
    jac = np.zeros((3, m.nv))
    turn = np.zeros((3, m.nv))
    for i in range(1000):
        mujoco.mj_jac(m, d, jac, turn, d.xpos[body], gripper)
        a = np.vstack([jac[:, dofs], 0.03 * turn[:, dofs]])
        d.ctrl[act] += DT * a.T @ np.linalg.solve(a @ a.T + 1e-6 * np.eye(6),
                                                 [0, -0.02, 0, 0, 0, 0])
        mujoco.mj_step(m, d)
        if np.linalg.norm(in_hand() - start) > 0.001:
            break
        pushed += 0.08 * (seen._push(m, d) - pushed)
        if i % 3 == 0:
            seen.step(m, d)
        if seen.seated or pushed > 9:
            break
    assert seen.seated or pushed > 6, pushed


def test_a_seated_plug_stays_seated_when_a_robot_comes():
    """The recompile that lets a robot in builds the weld open; the latch closes it again."""
    wo.set_engine("molmospaces")
    wo.set_objects("charge-phone")
    world = World(scenes.load("molmospaces", "ithor:1"))
    surfaces = placement.SceneSurfaces(world.model, copy.copy(world.data),
                                       world.scene.geomgroup,
                                       facts=world.scene.survey_facts(world.model,
                                                                      copy.copy(world.data)))
    world.stage_scene(placement.stage_objects(world, surfaces))
    assert world.latch is not None and not world.latch.seated
    at = world.data.body("task_charger/plug").xpos.copy()       # on this scene's own table
    mujoco.mj_step(world.model, world.data, 500)
    assert np.linalg.norm(world.data.body("task_charger/plug").xpos - at) < 1e-3
    world.latch.seated = True
    rm = robot_model.load(registry.get("so101"))
    with pytest.raises(placement.Refused, match="--at X Y DEG"):
        placement.place(world, surfaces, rm, "worktop", False, "so101/")
    frame, yaw = world.scene_staging.frame_pos, world.scene_staging.yaw
    xy = (wo.base_frame(frame, yaw) @ [1.05, 0.42, 0, 1])[:2]
    place = placement.place_at(world, surfaces, rm, (*xy, yaw + math.pi / 2), "so101/")
    world.add(Instance("so101", rm, "so101/", place.surface, place.xyz, place.yaw))
    assert world.latch.seated and world.data.eq_active[world.latch.eq]
    assert world.model.geom_rgba[world.model.geom("task_phone/battery").id][3] == 1
