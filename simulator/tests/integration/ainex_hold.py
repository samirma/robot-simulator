"""The AiNex's hands on a stick, for `test_ainex_hands.py`: run with an engine's own python, it
prints, as JSON, how far the stick moved and turned in the hand in every trial.

Usage: ainex_hold.py ENGINE SCENE. The robot stands on a plain floor, under the solver options
of that scene. The walk replays one period of the vendor's own gait, `ainex_gait.json`: the
twelve joint targets that its closed gait engine sent over the wire for the recorded example
walk, arms swinging, sampled every 0.02 s."""

import contextlib
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))

import mjutil  # noqa: E402
import registry  # noqa: E402
import scenes  # noqa: E402

GAIT = json.loads((Path(__file__).parent / "ainex_gait.json").read_text())
FRAME, PERIODS, RAMP = 0.02, 15, 2.0          # s, the walk's periods, s to reach its full stride
RADIUS, LENGTH, MASS = 0.0115, 0.54, 0.128    # the stick's (m, kg)
#: the hand's jaw before and after closing (rad, the right hand's sign)
OPEN, CLOSED = 0.8, -0.61
#: where the stick's middle is offered, in the frame of the right hand's fixed link (m): in the
#: bend of the fingers, and nearer their tips
SEATS = {"bend": (0.1, -0.1257, -0.0169), "tips": (0.1, -0.1095, -0.0245)}


def options_of(engine, scene):
    with contextlib.redirect_stdout(sys.stderr):
        return scenes.load(engine, scene).spec.option


class Trial:
    def __init__(self, options, seat, side):
        spec = mujoco.MjSpec.from_file(str(registry.get("ainex").model_path()))
        for name in dir(options):
            if not name.startswith("_"):
                setattr(spec.option, name, getattr(options, name))
        key = spec.keys[0]
        home, ctrl = np.array(key.qpos), np.array(key.ctrl)
        mjutil.spec_delete(spec, key)          # it has no place for the stick's joint
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
        stick = spec.worldbody.add_body(name="stick", pos=[0, 0, 3])
        stick.add_freejoint(name="stick")
        stick.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, mass=MASS,
                       size=[RADIUS, LENGTH / 2, 0])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.side, self.sign = side, {"r": 1, "l": -1}[side]
        self.d.qpos[:len(home)], self.d.ctrl[:] = home, ctrl
        self.hand, self.stick = self.d.body(f"{side}_el_yaw_link"), self.d.body("stick")
        self.weight = MASS * -self.m.opt.gravity[2]
        self.grip(OPEN)
        self.run(1.5)
        self.close_on_the_stick(SEATS[seat])
        self.held = self.in_hand()

    def grip(self, angle):
        self.d.ctrl[self.m.actuator(f"{self.side}_gripper").id] = self.sign * angle

    def run(self, seconds, each=lambda: None):
        for _ in range(round(seconds / self.m.opt.timestep)):
            each()
            mujoco.mj_step(self.m, self.d)

    def close_on_the_stick(self, seat):
        """The stick hangs still and weightless until the hand has closed on it."""
        joint = self.m.joint("stick")
        q, v = joint.qposadr[0], joint.dofadr[0]
        R = self.hand.xmat.reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([R[:, 1], R[:, 2], R[:, 0]]).ravel())
        x, y, z = seat
        self.d.qpos[q:q + 7] = [*(self.hand.xpos + R @ [x, self.sign * y, z]), *quat]
        self.d.qvel[v:v + 6] = 0
        self.m.dof_damping[v:v + 6] = [3, 3, 3, 0.03, 0.03, 0.03]
        self.pull((0, 0, 0))
        self.grip(CLOSED)
        self.run(4.0)
        self.m.dof_damping[v:v + 6] = 0
        self.pull((0, 0, -1))

    def pull(self, direction):
        """The stick's weight along a direction of the world, or none."""
        force = self.weight * np.array(direction, float)
        force[2] += self.weight                       # instead of gravity's
        self.d.xfrc_applied[self.m.body("stick").id, :3] = force

    def in_hand(self):
        R = self.hand.xmat.reshape(3, 3)
        return R.T @ (self.stick.xpos - self.hand.xpos), R.T @ self.stick.xmat.reshape(3, 3)[:, 2]

    def moved(self):
        (p0, a0), (p1, a1) = self.held, self.in_hand()
        return {"moved_mm": 1000 * float(np.linalg.norm(p1 - p0)),
                "turned_deg": math.degrees(math.acos(min(1.0, abs(float(a0 @ a1)))))}

    def stand(self):
        self.run(10.0)
        return self.moved()

    def weight_along(self, axis, sign):
        """The stick's weight along an axis of the hand."""
        self.run(10.0, lambda: self.pull(sign * self.hand.xmat.reshape(3, 3)[:, axis]))
        return self.moved()

    def walk(self):
        d = self.d
        ids = [self.m.actuator(j).id for j in GAIT["joints"]]
        stand, frames = d.ctrl[ids].copy(), np.array(GAIT["frames"])
        start, t0 = d.body("base_link").xpos.copy(), d.time

        def stride():
            k = (d.time - t0) / FRAME
            a, b = frames[int(k) % len(frames)], frames[(int(k) + 1) % len(frames)]
            d.ctrl[ids] = stand + min(1.0, (d.time - t0) / RAMP) * (a + (k % 1) * (b - a) - stand)

        self.run(PERIODS * len(frames) * FRAME, stride)
        d.ctrl[ids] = stand
        self.run(1.5)
        way = d.body("base_link").xpos - start
        return {**self.moved(), "walked_m": float(np.linalg.norm(way[:2])), "sunk_m": -float(way[2])}


def main(engine, scene):
    options = options_of(engine, scene)
    out = {}
    for seat in SEATS:
        for side in "rl":
            out[f"{seat} {side} standing"] = Trial(options, seat, side).stand()
            for axis in range(3):
                for sign in (1, -1):
                    out[f"{seat} {side} weight along {'+' if sign > 0 else '-'}{'xyz'[axis]}"] = \
                        Trial(options, seat, side).weight_along(axis, sign)
            out[f"{seat} {side} walking"] = Trial(options, seat, side).walk()
    print(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
