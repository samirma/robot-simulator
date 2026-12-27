"""A gripper holding one of RoboCasa's light objects, under the solver of the RoboCasa scenes
(`scenes.solve_by_island`; spec §2.1): the ROSMASTER X3 Plus picks a 15 g pepper mill lying on
the floor, raises it, turns it aside and puts it down, four times. With MuJoCo 3.3.1's CG solver
cut off at its default 100 iterations three of these four cycles lost the mill or diverged.
The same cycles again with the gripper told to close all the way, so its servo presses at its
torque limit: with MuJoCo's soft default contact the fingers sank 12 mm into the mill, squeezed
it out or made the state diverge.

The physics alone (no wire), stepped here as fast as it goes, on the `test` scene with a
RoboCasa scene's solver, cone, impratio and multi-CCD: no kitchen, so it takes about a minute.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from conftest import SIM, engine_ready

SCRIPT = r'''
import contextlib, importlib, json, math, sys
import mujoco, numpy as np
import mjutil, registry, robot_model, scenes, worktop_objects
from world import Instance, World

MILL, RID = "SaltShaker002", "rosmaster_x3_plus"
P = RID + "/"


def mill_spec():
    """The pepper mill as RoboCasa builds it, or None where its object set is not installed."""
    scenes.point_robocasa_assets()
    from robocasa.models.objects import kitchen_object_utils, kitchen_objects
    from robocasa.models.objects.objects import MJCFObject
    from robosuite.models.arenas import EmptyArena
    from robosuite.models.tasks import ManipulationTask
    importlib.reload(kitchen_objects)       # listed again, from this engine's assets
    cats = importlib.reload(kitchen_object_utils).OBJ_CATEGORIES
    cat = cats["salt_and_pepper_shaker"].get("lightwheel")
    path = next((p for p in (cat.mjcf_paths if cat else []) if p.split("/")[-2] == MILL), None)
    if path is None:
        return None
    kw = {k: v for k, v in cat.get_mjcf_kwargs().items() if k != "mjcf_path"}
    obj = MJCFObject(name="mill", mjcf_path=path, **kw)
    src = mujoco.MjSpec.from_string(ManipulationTask(
        mujoco_arena=EmptyArena(), mujoco_robots=[], mujoco_objects=[obj]).get_xml())
    root = src.body(obj.root_body)
    for j in list(root.joints):
        mjutil.spec_delete(src, j)
    worktop_objects._keep_own_assets(src, root)
    return src, root


def run():
    scene = scenes.load("robocasa", "test:1")
    got = mill_spec()
    if got is None:
        return {"skip": f"{MILL} is not installed"}
    src, root = got
    spec, opt = scene.spec, scene.spec.option
    scenes.solve_by_island(spec)
    opt.impratio, opt.cone = 20, mujoco.mjtCone.mjCONE_ELLIPTIC       # robosuite's
    opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    c, s, h = math.cos(1.1), math.sin(1.1), math.sqrt(0.5)             # lying, its top at 2.2 rad
    body = spec.worldbody.add_body(name="mill", pos=[1.5, -2.6, 0.033], quat=[c * h, -s * h, c * h, s * h])
    body.add_freejoint(name="mill_joint")
    bottom = worktop_objects._bottom(src, root.name, [1, 0, 0, 0])
    body.add_frame(pos=[0, 0, -bottom]).attach_body(root, "mill/", "")
    world = World(scene, log=lambda *a: None)
    rm = robot_model.load(registry.get(RID))
    world.add(Instance(id=RID, rm=rm, prefix=P, placement="floor",
                       xyz=np.array([3.268, -2.863, 0.0]), yaw=math.radians(135)))
    m, d = world.model, world.data
    joints = [f"arm_joint{i}" for i in range(1, 6)] + ["grip_joint"]
    act = [m.actuator(P + j).id for j in joints]
    mill, rootq = m.body("mill").id, m.joint(P + "root").qposadr[0]
    OPEN, (FIRM, LOOSE) = -1.54, GRIP
    fingers = {m.body(P + f"{s}link{i}").id for s in "rl" for i in (1, 2, 3)}
    mill_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == mill}
    sunk = 0.0
    W = mujoco.mjtWarning
    bad = lambda: sum(int(d.warning[w].number) for w in (W.mjWARN_BADQPOS, W.mjWARN_BADQVEL, W.mjWARN_BADQACC))
    LOW, SET, HIGH = [0, -1.4238, -.7036, -.9793], [0, -1.3854, -.7298, -.9915], [0, -.9997, -.6491, -1.4579]
    UP, ASIDE, REACH = [0, 0, -1.3, 1.3, 0], [1.57, 0, -1.3, 1.3, 1.57], 0.26
    mujoco.mj_step(m, d, nstep=1500)
    q0, rng, out, cut, steps = d.qpos.copy(), np.random.default_rng(1), [], 0, 0
    for _ in range(4):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        top = d.xmat[mill].reshape(3, 3)[:, 2]
        head = math.radians(rng.uniform(160, 200))
        at = d.xpos[mill][:2] + 0.05 * top[:2] - REACH * np.array([math.cos(head), math.sin(head)])
        at = at + rng.normal(0, 0.002, 2)
        d.qpos[rootq:rootq + 7] = rm.root_qpos([*at, 0.001], head + rng.normal(0, 0.008))
        j5 = (head - math.atan2(top[1], top[0]) + math.pi) % (2 * math.pi) - math.pi
        j5 += math.pi if j5 < -1.5 else -math.pi if j5 > 1.6 else 0.0
        cur = np.array([*HIGH, j5, OPEN])
        for j, v in zip(joints, cur):
            d.qpos[m.joint(P + j).qposadr[0]] = v
        for j, k in {"rlink_joint2": -1, "rlink_joint3": 1, "llink_joint1": -1, "llink_joint2": 1,
                     "llink_joint3": -1}.items():
            d.qpos[m.joint(P + j).qposadr[0]] = k * OPEN
        z = {}
        for name, ms, to in (
                ("start", 400, cur), ("down", 1200, [*LOW, j5, OPEN]), ("close", 800, [*LOW, j5, FIRM]),
                ("raise", 1200, [*HIGH, j5, FIRM]), ("up", 2000, [*UP, FIRM]), ("aside", 2000, [*ASIDE, FIRM]),
                ("hold", 4000, [*ASIDE, LOOSE]), ("firm", 500, [*ASIDE, FIRM]), ("back", 2000, [*UP, FIRM]),
                ("over", 2000, [*HIGH, j5, FIRM]), ("set", 1500, [*SET, j5, FIRM]),
                ("open", 800, [*SET, j5, OPEN]), ("off", 1200, [*HIGH, j5, OPEN])):
            to, n = np.array(to, float), ms // 20
            for i in range(n + 20):
                d.ctrl[act] = cur + (to - cur) * min(1.0, (i + 1) / n)
                for _ in range(10):
                    mujoco.mj_step(m, d)
                    cut += int(d.solver_niter[:max(1, min(d.nisland, 20))].max() >= m.opt.iterations)
                    steps += 1
                    if bad():        # a broken state only gets slower to step
                        return {"cycles": [*out, {"diverged": bad(), "during": name}]}
                    for c in range(d.ncon):
                        pair = {int(b) for b in m.geom_bodyid[d.contact.geom[c]]}
                        if d.contact.dist[c] < sunk and pair & fingers and pair & mill_bodies:
                            sunk = float(d.contact.dist[c])
            cur = to
            z[name] = round(float(d.xpos[mill][2]), 3)
        out.append({"diverged": bad(), "held": z["hold"], "over": z["over"], "down": z["off"]})
    return {"cycles": out, "cut_off": cut / steps, "sunk_mm": -1000 * sunk}


with contextlib.redirect_stdout(sys.stderr):
    result = run()
print(json.dumps(result))
'''


@pytest.mark.parametrize("grip", [(-0.55, -0.62), (0.0, 0.0)], ids=["firm", "closed all the way"])
def test_a_light_object_stays_in_the_gripper(tmp_path, grip):
    if not engine_ready("robocasa"):
        pytest.skip("robocasa is not set up")
    script = tmp_path / "grasp.py"
    script.write_text(f"GRIP = {grip!r}\n{SCRIPT}")
    cmd = (f'source "{SIM / "robocasa" / "env.sh"}" >/dev/null; '
           f'exec "{SIM / "robocasa" / ".venv" / "bin" / "python"}" "{script}"')
    out = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         stdin=subprocess.DEVNULL, text=True, timeout=600, env=dict(os.environ),
                         cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-3000:]
    # MuJoCo prints its own warnings of a divergence to stdout as well
    got = json.loads(next(l for l in out.stdout.splitlines() if l.startswith("{")))
    if "skip" in got:
        pytest.skip(got["skip"])
    for cycle in got["cycles"]:
        assert not cycle["diverged"], got
        assert cycle["held"] > 0.3 and cycle["over"] > 0.06 and cycle["down"] < 0.05, got
    assert got["sunk_mm"] < 3.0, got        # rigid fingers on a rigid object
    assert got["cut_off"] < 0.01, got       # the solver converges within its limit
