"""The judging half of the end-to-end torque check of the AiNex (e2e/test_robots.py
`torque_off_problems`), on the simulated robot itself: unpowered servos pass it, and servos
still powered, following their command or merely holding, fail it."""

import math

import mujoco
import pytest

import motion
from test_lidar_cells import check  # noqa: F401  (the e2e module, loaded without Docker)
from test_world import make_world, spawn


def readings(w):
    """The `readings` operation's joints, for the joints the check commands."""
    m, d = w.model, w.data
    out = {}
    for name in ("r_gripper", "head_tilt"):
        j = m.joint("ainex/" + name)
        out[name] = {"position": float(d.qpos[j.qposadr[0]]),
                     "effort": float(d.qfrc_actuator[j.dofadr[0]])}
    return out


@pytest.mark.parametrize("off, commanded, found", [
    (True, True, []),
    (False, True, ["r_gripper's actuator force", "head_tilt's actuator force", "not limp",
                   "moved the unpowered right gripper"]),
    (False, False, ["r_gripper's actuator force", "head_tilt's actuator force", "not limp"]),
])
def test_only_unpowered_servos_pass_the_torque_check(check, off, commanded, found):  # noqa: F811
    w, s = make_world()
    spawn(w, s, "ainex", "floor")

    def run(seconds):
        mujoco.mj_step(w.model, w.data, nstep=round(seconds / w.model.opt.timestep))

    run(1.0)
    j0 = readings(w)
    for j in check.SERVO_STEP:
        w.set_power("ainex/" + j, not off)
    run(0.5)
    if commanded:
        w.set_ctrl({"ainex/" + j: j0[j]["position"] + n * math.radians(240.0) / 1000.0
                    for j, n in check.SERVO_STEP.items()})
    run(1.5)
    problems = check.torque_off_problems(j0, readings(w),
                                         motion.tol("ainex", "head joint")["absolute"])
    assert len(problems) == len(found), problems
    assert all(f in p for f, p in zip(found, problems)), problems
