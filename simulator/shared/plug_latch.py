"""The phone's port and the charger's plug (spec §2.3 *Table sets*, `charge-phone`): the plug
snaps in when it is pushed home, and comes out when it is pulled hard enough.

MuJoCo has no snap fit, so the detent is a weld between phone and plug that this module
switches. It closes once the plug is in the port, straight, and has been pressed into it with
`PUSH` newtons without a break for `HOLD` seconds: as much as a real USB-C socket asks, and
more than a phone standing free gives, which slides away at 1.1 N -- a jab lasts too short. It
opens when the plug is pulled along the port with more than `RELEASE` newtons.

`World` calls `step` between batches of physics steps and `restore` after each recompile.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

import table_sets

PHONE, PORT, PLUG = "task_phone/phone", "task_phone/port", "task_charger/plug"
WELD = "task_plugged"
#: N and s: what presses the plug home; N: what pulls it out
PUSH, HOLD, RELEASE = 3.0, 0.2, 8.0
#: m, m, deg: how deep, how centred and how straight the plug is when it snaps in; and how
#: far out it must have been before it snaps in again
DEPTH, SIDE, ANGLE, CLEAR = 0.0045, 0.0015, 8.0, 0.002
#: s: push and pull are smoothed over this
_SMOOTH = 0.03
#: m: the plug's front face to the phone when seated
_GAP = 0.0003
#: the seated plug's axes in the phone's frame: its tip into the port, its 12 mm side up
_SEAT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_SCREEN = {True: {"screen": (.05, .10, .18, 1), "battery": (.75, .78, .80, 1),
                  "level": (.15, .80, .30, 1)},
           False: {"screen": (.02, .03, .05, 1), "battery": (0, 0, 0, 0), "level": (0, 0, 0, 0)}}


def add_weld(spec) -> None:
    """The detent, open, in a spec that holds the phone and the plug."""
    eq = spec.add_equality(name=WELD, type=mujoco.mjtEq.mjEQ_WELD,
                           objtype=mujoco.mjtObj.mjOBJ_BODY, name1=PHONE, name2=PLUG)
    eq.active = False
    eq.solref = [0.004, 1.0]


class PlugLatch:
    def __init__(self, model):
        self.seated = False
        self._flipped = False       # a USB-C plug goes in either way up
        self._wait_out = False      # pulled out: it snaps in again only after leaving
        self._pressed = 0.0
        self._force = 0.0
        self._time = None
        self._bind(model)

    def _bind(self, m) -> None:
        self.phone, self.port, self.plug = (m.body(n).id for n in (PHONE, PORT, PLUG))
        self.eq = m.equality(WELD).id

    def restore(self, m, d) -> None:
        """After a recompile, which builds the weld open again."""
        self._bind(m)
        self._apply(m, d)

    def _apply(self, m, d) -> None:
        if self.seated:
            turn = np.diag([1.0, -1.0, -1.0]) if self._flipped else np.eye(3)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (_SEAT @ turn).ravel())
            m.eq_data[self.eq, :3] = 0.0                         # the plug's own origin
            m.eq_data[self.eq, 3:6] = (0.0, -table_sets.PHONE[1] - _GAP, 0.0)
            m.eq_data[self.eq, 6:10] = q
            m.eq_data[self.eq, 10] = 1.0
        d.eq_active[self.eq] = int(self.seated)
        for name, rgba in _SCREEN[self.seated].items():
            m.geom_rgba[m.geom(f"task_phone/{name}").id] = rgba

    def fit(self, d):
        """The tip's depth in the port (m), its sideways error (m), its angle (deg) and
        whether it is the other way up."""
        rot = d.xmat[self.phone].reshape(3, 3)
        at = rot.T @ (d.xpos[self.plug] - d.xpos[self.port])
        off = (rot @ _SEAT).T @ d.xmat[self.plug].reshape(3, 3)
        flipped = off[1, 1] < 0
        if flipped:
            off = np.diag([1.0, -1.0, -1.0]) @ off
        angle = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(off) - 1) / 2))))
        return table_sets.TIP[2] + at[1], math.hypot(at[0], at[2]), angle, flipped

    def _push(self, m, d) -> float:
        """The force (N) of the plug on the phone, into the port."""
        into, total, f = d.xmat[self.phone].reshape(3, 3)[:, 1], 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if {b1, b2} != {self.phone, self.plug}:
                continue
            mujoco.mj_contactForce(m, d, i, f)
            on_second = f[:3] @ c.frame.reshape(3, 3)
            total += float(on_second @ into) * (1.0 if b2 == self.phone else -1.0)
        return total

    def _pull(self, d) -> float:
        """The force (N) the weld holds along the port."""
        rows = np.flatnonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                              & (d.efc_id == self.eq))
        if len(rows) < 3:
            return 0.0
        return abs(float(d.efc_force[rows[:3]] @ d.xmat[self.phone].reshape(3, 3)[:, 1]))

    def step(self, m, d) -> None:
        dt = 0.0 if self._time is None else d.time - self._time
        self._time = d.time
        if not self.seated and np.abs(d.xpos[self.plug] - d.xpos[self.port]).max() > 0.02:
            self._pressed = self._force = 0.0
            self._wait_out = False
            return
        force = self._pull(d) if self.seated else self._push(m, d)
        self._force += min(1.0, dt / _SMOOTH) * (force - self._force)
        if self.seated:
            if self._force > RELEASE:
                self.seated, self._wait_out = False, True
                self._force = self._pressed = 0.0
                self._apply(m, d)
            return
        depth, side, angle, flipped = self.fit(d)
        if depth < CLEAR:
            self._wait_out = False
        home = (not self._wait_out and depth > DEPTH and side < SIDE and angle < ANGLE
                and self._force >= PUSH)
        self._pressed = self._pressed + dt if home else 0.0
        if self._pressed >= HOLD:
            self.seated, self._flipped, self._force = True, bool(flipped), 0.0
            self._apply(m, d)
