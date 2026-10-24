"""The reBot B601-RS holds what its jaws close on (robot specification import.md A1, finger
contact stiffness): on ithor:1, with the kitchen's own solver options, the engine's apple and
egg held weightless between the open pads, the gripper closed at full torque or step by step
to contact and a small squeeze; then the object's weight restored and the arm swung. The
object stays where the jaws closed on it. MuJoCo's default contact let the pads sink into a
0.1 kg object at the gripper's force, and the object squeezed out of the jaws."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

import placement  # noqa: E402
import registry  # noqa: E402
import robot_model  # noqa: E402
import scenes  # noqa: E402
import worktop_objects as wo  # noqa: E402
from world import Instance, World  # noqa: E402

RID, P = "rebot_b601_rs", "rebot_b601_rs/"
#: the gripper's command when open, and the steps of a close to contact (motor rad)
OPEN, STEP = 5.0, 0.05
#: a step has settled after this long (the loop's time constant is 0.08 s); contact is the
#: settled torque rising above CONTACT; the hold squeezes SQUEEZE past it
SETTLE, CONTACT, SQUEEZE = 0.4, 0.15, 0.01


def _id(m, kind, name):
    return mujoco.mj_name2id(m, kind, name)


def _world():
    wo.set_engine("molmospaces")
    if wo.missing_assets():
        pytest.skip("the worktop objects' assets are missing (run.sh setup)")
    w = World(scenes.load("molmospaces", "ithor:1"))
    s = placement.SceneSurfaces(w.model, w.data)
    w.stage_scene(placement.stage_objects(w, s))
    r = registry.get(RID)
    rm = robot_model.load(r)
    pl = placement.place(w, s, rm, "worktop", r.mobile, P)
    w.add(Instance(RID, rm, P, "worktop", pl.xyz, pl.yaw), staging=pl.staging)
    return w.model, w.data


def _points(m, d, geoms):
    out = []
    for g in geoms:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(out)


def _pad_centre(m, d, site):
    """The point midway between the two front finger pads, in the world."""
    R, o = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    fronts = [g for g in range(m.ngeom) if m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
              and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]).endswith("_finger_front")]
    loc = (_points(m, d, fronts) - o) @ R
    return o + R @ ((loc.min(0) + loc.max(0)) / 2)


def _object(m, name):
    """The object's free joint, its root body and the body carrying its mass."""
    j = _id(m, mujoco.mjtObj.mjOBJ_JOINT, f"task_{name}_joint")
    root = m.jnt_bodyid[j]
    bodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body_rootid[root]
              and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).startswith(f"task_{name}")]
    return j, root, max(bodies, key=lambda b: m.body_mass[b]), bodies


@pytest.mark.parametrize("close", ["full", "steps"])
@pytest.mark.parametrize("obj", ["apple", "egg"])
def test_the_gripper_holds_what_it_closes_on(obj, close):
    m, d = _world()
    grip, j1, j2, j3 = (_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, P + n)
                        for n in ("gripper", "joint1", "joint2", "joint3"))
    site = _id(m, mujoco.mjtObj.mjOBJ_SITE, P + "gripper_end")
    j, root, heavy, bodies = _object(m, obj)
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]

    def run(s):
        for _ in range(int(round(s / m.opt.timestep))):
            mujoco.mj_step(m, d)

    # the arm raised so the jaws are in free space, the jaws fully open
    d.ctrl[j2], d.ctrl[j3], d.ctrl[grip] = 1.2, 1.0, OPEN
    run(4.0)
    assert d.actuator_length[grip] == pytest.approx(OPEN, abs=0.01)
    # the object centred between the pads by its collision meshes, held weightless
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_dataid[g] >= 0
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    pts = _points(m, d, geoms)
    d.qpos[qa:qa + 3] += _pad_centre(m, d, site) - (pts.min(0) + pts.max(0)) / 2
    d.qvel[va:va + 6] = 0.0
    d.xfrc_applied[heavy, 2] = -m.body_subtreemass[root] * m.opt.gravity[2]
    mujoco.mj_forward(m, d)
    R = d.site_xmat[site].reshape(3, 3)
    width = float(np.ptp((_points(m, d, geoms) - d.site_xpos[site]) @ R[:, 1]))
    run(0.3)

    if close == "full":
        d.ctrl[grip] = 0.15
        run(3.0)
    else:
        q, touched = OPEN, None
        while q > 0.15 and touched is None:
            q -= STEP
            d.ctrl[grip] = q
            run(SETTLE)
            if abs(d.actuator_force[grip]) > CONTACT:
                touched = float(d.actuator_length[grip])
        assert touched is not None, "the jaws closed without the gripper's torque rising"
        # contact where the jaws are as wide as the object: 0.016 m of gap per motor rad
        assert touched * 0.016 == pytest.approx(width, abs=0.004)
        d.ctrl[grip] = touched - SQUEEZE
    run(1.0)

    def in_jaws():
        Rg = d.site_xmat[site].reshape(3, 3)
        return Rg.T @ (d.subtree_com[root] - d.site_xpos[site])

    closed_on = in_jaws()
    d.xfrc_applied[heavy, 2] = 0.0
    run(2.0)
    q1 = d.ctrl[j1]
    for k in range(101):
        d.ctrl[j1] = q1 + 0.8 * math.sin(math.pi * k / 100)
        run(0.02)
    run(1.0)
    moved = np.linalg.norm(in_jaws() - closed_on)
    assert moved < 0.003, f"the {obj} moved {moved * 1000:.1f} mm in the jaws"
