"""The one simulation: a scene, the robots spawned into it, and its physics loop.

The world owns the MuJoCo spec, model and data. A robot is added or removed by editing
the spec and recompiling with `MjSpec.recompile`, which carries simulation time and the
positions, velocities, actuator activations and controls of every element that survives
into the new model -- scene objects and the other robots keep moving as they were, and
no controller or watchdog state is reinitialised (the wire-side controllers never notice).

The six worktop objects are the scene's own, staged once at start (`stage_scene`). An arm
placed where they are leaves them untouched. An arm placed elsewhere comes with a staging
(`worktop_objects.Staging`): the six objects staged around it while it is here, and the
scene's loose objects cleared from its working area. Both enter in the robot's own
recompile and leave in the recompile that removes it: the six objects are back where the
scene staged them, and a cleared object comes back with the position and velocity it had
when it was cleared. A staging only moves the scene's objects: in a scene that started
without them a robot comes with none, and `add` refuses one.

Physics runs on its own thread against the wall clock. Everything that reads or writes
the model or data holds `world.lock`. Resting scene objects sleep (`_sleep_at_rest`).
"""

from __future__ import annotations

import collections
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

import mjutil
import plug_latch
from robot_model import RobotModel

STEP_BATCH = 3          # physics steps per call between serving other threads
#: MuJoCo 3.3.1 (RoboCasa's pin) now and then refuses a valid robot with this error. The
#: spec it refused stays refused, but the same robot attached again after the rollback
#: compiles: how often `World.add` attaches it. The one cause found, masses taken from geoms
#: by the scene's rule, is met in `robot_model._own_inertias`; attaching again did not help there
SPURIOUS_COMPILE_ERROR = "mass and inertia of moving bodies must be larger than mjMINVAL"
ADD_ATTEMPTS = 3
RTF_WINDOW_S = 10.0
RTF_WARN = 0.90
#: completed real-time-factor windows kept for the control port's `rtf` answer (an hour)
RTF_HISTORY = 360
#: MuJoCo's island sleeping (MuJoCo 3.4 and later: the MolmoSpaces engine's; RoboCasa pins
#: 3.3.1, which has none)
SLEEP = getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", None)


def _sleep_at_rest(spec) -> None:
    """Resting islands sleep (MuJoCo's island sleeping): an island whose every tree has
    moved slower than `opt.sleep_tolerance` for a few steps is left out of collision and the
    solver until an awake tree touches it or its state is set, and a recompile wakes every
    tree. The compiler never lets an actuated tree sleep (`mjSLEEP_AUTO_NEVER`), so a robot
    -- every robot has actuators -- is always awake and its commands always act, and an
    object it holds or pushes is in its island. Without it the resting contacts of the
    scene's own furniture and clutter take most of every step: on ithor:1 with the reBot on
    the worktop and the ROSMASTER on the floor 3.3 ms per 2 ms step (a real-time factor of
    0.6), 1.5 ms with it. What a sleeping object leaves out is its creep below the
    tolerance (at most 8e-5 in any coordinate over 5 s)."""
    if SLEEP is not None:
        spec.option.enableflags |= int(SLEEP)


def _no_autoreset(model) -> None:
    """MuJoCo resets the whole simulation -- time, every robot and scene object -- to its
    initial state when a step goes bad. There is no reset (simulator/README.md, Timing):
    a step's result stands as the physics computed it."""
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)


#: MuJoCo's own signs of a state it cannot step on from: a position, velocity or acceleration
#: that is not finite or is beyond 1e10
_BAD_STATE = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
              mujoco.mjtWarning.mjWARN_BADQACC)


def _broken(model, data) -> str | None:
    """Why the physics state is no longer one, naming the body it went wrong at; None while it
    is sound. Such a state never comes back and spreads to whatever touches it, and there is no
    reset, so the simulation ends on it (spec §3) rather than serve a robot made of NaN."""
    if not any(data.warning[w].number for w in _BAD_STATE) and np.isfinite(data.qvel).all() \
            and np.isfinite(data.qpos).all():
        return None
    speed = np.nan_to_num(np.abs(data.qvel), nan=np.inf, posinf=np.inf)
    body = model.body(model.dof_bodyid[int(np.argmax(speed))]).name if model.nv else "?"
    touching = sorted({model.body(b).name for g in data.contact.geom[:data.ncon]
                       for b in model.geom_bodyid[g]
                       if body in (model.body(x).name for x in model.geom_bodyid[g])} - {body})
    return (f"the physics broke down at simulated time {data.time:.3f} s: the state of {body} "
            f"is no longer a number"
            + (f" (it touched {', '.join(touching)})" if touching else ""))


@dataclass
class Instance:
    """A robot in the world (pending while its spawn starts up, then running)."""

    id: str
    rm: RobotModel
    prefix: str
    placement: str
    xyz: np.ndarray
    yaw: float
    ports: tuple = ()
    state: str = "pending"
    token: str = ""
    body: object = None
    wires: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    #: the objects staged with a worktop robot (`worktop_objects.Staging`), or None
    staging: object = None


class Mirror:
    """A private MjData that reproduces the world's geometry from a snapshot, so ray casts
    and scene updates for rendering run on their own thread, not the physics one."""

    def __init__(self):
        self.version = -1
        self.model = None
        self.data = None

    def update(self, snap: dict):
        if snap["version"] != self.version:
            self.model = snap["model"]
            self.data = mujoco.MjData(self.model)
            self.version = snap["version"]
        d = self.data
        d.qpos[:] = snap["qpos"]
        d.mocap_pos[:] = snap["mocap_pos"]
        d.mocap_quat[:] = snap["mocap_quat"]
        d.time = snap["time"]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_camlight(self.model, d)
        return self.model, d


class World:
    def __init__(self, scene, log=None):
        self.scene = scene
        self.spec = scene.spec
        self.lock = threading.RLock()
        self.log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        _sleep_at_rest(self.spec)
        self.model = self.spec.compile()
        _no_autoreset(self.model)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        #: bumped at every recompile: renderers and bindings rebuild on a change.
        self.version = 0
        self.robots: dict[str, Instance] = {}
        #: the six worktop objects, part of the scene itself once staged (`stage_scene`)
        self.scene_staging = None
        #: the snap fit of a table set's plug and port (`plug_latch.py`), where it has one
        self.latch = None
        self.scene_nbody = self.model.nbody
        self.scene_ngeom = self.model.ngeom
        #: the bare scene's extent: what the renderers size directional-light shadows by.
        #: The composed world's own stat.extent also spans the objects parked SUNK_DEPTH
        #: under the floor, which spread one shadow map over five times the room.
        self.scene_extent = float(self.model.stat.extent)
        self._stop = threading.Event()
        self._thread = None
        #: called once, with why, when the physics can no longer be computed (`_broken`)
        self.on_broken = None
        self.rtf = 1.0
        #: every completed RTF window, oldest first: (wall start, wall end, rtf), wall times
        #: in epoch seconds -- what a check needs to know whether an interval it measured
        #: ran in real time (spec §3 Timing: nothing is claimed for an interval below 0.90)
        self.rtf_windows = collections.deque(maxlen=RTF_HISTORY)
        self._calls = queue.SimpleQueue()
        # actuator targets from the wires, by full actuator name, applied by the physics
        # thread before its next step (see set_ctrl)
        self._ctrl_lock = threading.Lock()
        self._ctrl_pending: dict = {}
        #: unpowered actuators, by full name -> the (gain, bias) they have powered; their
        #: model's gain and bias are zero (see set_power)
        self._unpowered: dict = {}

    # ------------------------------------------------------------------ robots

    def add(self, inst: Instance, staging=None) -> None:
        """Attach the robot at its pose -- with its staging (`worktop_objects.Staging`: the
        scene's six objects moved to it, scene objects cleared) if it has one -- and
        recompile once, keeping every other state. On failure both are rolled back and the
        world is unchanged; after MuJoCo's spurious refusal (SPURIOUS_COMPILE_ERROR) the robot
        is attached again from there. A scene without worktop objects takes no staging (spec
        §2.3: a robot's spawn never brings them)."""
        if staging is not None and self.scene_staging is None:
            raise ValueError("a staging moves the scene's worktop objects, and this scene "
                             "has none: a robot's spawn never brings them")
        with self.lock:
            for attempt in range(1, ADD_ATTEMPTS + 1):
                try:
                    return self._attach(inst, staging)
                except ValueError as exc:
                    if SPURIOUS_COMPILE_ERROR not in str(exc) or attempt == ADD_ATTEMPTS:
                        raise
                    self.log(f"MuJoCo refused {inst.id} ({exc}); attaching it again")

    def _attach(self, inst: Instance, staging) -> None:
        """One attempt of `add`, rolled back when it fails."""
        with self.lock:
            rm = inst.rm
            spec = rm.spec.copy() if hasattr(rm.spec, "copy") else rm.spec
            self._contact_bits(spec, inst)
            top = spec.body(rm.root)
            staged = False
            displaced = None
            body = None
            try:
                if staging is not None:
                    staging.capture(self.model, self.data)
                    staged = True
                    # this arm stands elsewhere than the scene's own objects: they move to
                    # it for as long as it is here
                    displaced = self.scene_staging
                    displaced.remove_objects(self.spec)
                    staging.apply(self.spec)
                frame = self.spec.worldbody.add_frame(pos=[float(v) for v in inst.xyz],
                                                      quat=mjutil.yaw_quat(inst.yaw))
                body = frame.attach_body(top, inst.prefix, "")
                inst.body = body
                model, data = self.spec.recompile(self.model, self.data)
            except Exception:
                if body is not None:
                    mjutil.spec_delete(self.spec, body)
                self._drop_prefixed(inst.prefix)
                if staged:
                    staging.undo(self.spec)
                if displaced is not None:
                    displaced.add_objects(self.spec)
                inst.body = None
                raise
            if displaced is not None:
                staging.place_objects(model, data)
                inst.info["displaced_scene_objects"] = True
            self._pose_new(model, data, inst)
            mujoco.mj_forward(model, data)
            inst.staging = staging
            self._swap(model, data)
            self.robots[inst.id] = inst

    def stage_scene(self, staging) -> None:
        """Make the worktop objects part of the scene (spec §2.2): staged once, at start,
        whatever robots come later, and never taken out. Counted in the scene's own body
        and geom totals."""
        with self.lock:
            staging.capture(self.model, self.data)
            staging.apply(self.spec)
            try:
                model, data = self.spec.recompile(self.model, self.data)
            except Exception:
                staging.undo(self.spec)
                raise
            mujoco.mj_forward(model, data)
            self.scene_staging = staging
            self.scene_nbody = model.nbody
            self.scene_ngeom = model.ngeom
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, plug_latch.WELD) >= 0:
                self.latch = plug_latch.PlugLatch(model)
            self._swap(model, data)

    ROBOT_BITS = [1 << k for k in range(1, 16)]

    def _contact_bits(self, spec, inst: Instance) -> None:
        """Robots collide with each other as they do with the scene. Each robot gets a
        contact bit of its own: its collision geoms add it to their contype and every
        other robot's bit to their conaffinity, so two robots always form a contact pair
        while a robot's own geoms keep exactly the self-collision its model defines."""
        used = {r.info.get("bit") for r in self.robots.values()}
        bit = next(b for b in self.ROBOT_BITS if b not in used)
        inst.info["bit"] = bit
        others = sum(self.ROBOT_BITS) & ~bit
        for g in spec.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            g.contype = int(g.contype) | bit
            g.conaffinity = int(g.conaffinity) | others

    def _pose_new(self, model, data, inst: Instance) -> None:
        """A freshly attached robot starts at its home configuration, at rest, with
        its position servos holding that configuration."""
        for name, q in inst.rm.home.items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, inst.prefix + name)
            if j < 0:
                continue
            data.qpos[model.jnt_qposadr[j]] = q
            data.qvel[model.jnt_dofadr[j]] = 0.0
        for a in range(model.nu):
            name = model.actuator(a).name
            if not name.startswith(inst.prefix):
                continue
            data.ctrl[a] = self.hold_value(model, data, a)
        if inst.rm.floating:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, inst.prefix + "root")
            if j >= 0:
                adr = model.jnt_qposadr[j]
                data.qpos[adr:adr + 7] = inst.rm.root_qpos(inst.xyz, inst.yaw)
                data.qvel[model.jnt_dofadr[j]:model.jnt_dofadr[j] + 6] = 0.0

    @staticmethod
    def hold_value(model, data, a: int) -> float:
        """The control that holds an actuator still: its joint position for a position
        servo, zero for a velocity or torque actuator."""
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and \
                model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and \
                model.actuator_biasprm[a][1] != 0:
            j = model.actuator_trnid[a][0]
            q = float(data.qpos[model.jnt_qposadr[j]])
            lo, hi = model.actuator_ctrlrange[a]
            if model.actuator_ctrllimited[a]:
                q = min(max(q, lo), hi)
            return q
        return 0.0

    def remove(self, rid: str) -> Instance | None:
        with self.lock:
            inst = self.robots.pop(rid, None)
            if inst is None:
                return None
            if inst.body is not None:
                mjutil.spec_delete(self.spec, inst.body)
                self._drop_prefixed(inst.prefix)
                if inst.staging is not None:
                    # its objects go with it; the scene objects cleared for them come back
                    inst.staging.undo(self.spec)
                back = inst.info.pop("displaced_scene_objects", False)
                if back:
                    self.scene_staging.add_objects(self.spec)   # the scene's own, again
                model, data = self.spec.recompile(self.model, self.data)
                if inst.staging is not None:
                    inst.staging.restore_state(model, data)
                if back:
                    self.scene_staging.place_objects(model, data)
                mujoco.mj_forward(model, data)
                self._swap(model, data)
            return inst

    def _drop_prefixed(self, prefix: str) -> None:
        """Remove the attached robot's leftover assets and frames."""
        for coll in ("meshes", "materials", "textures", "actuators", "sensors",
                     "equalities", "excludes", "tendons", "pairs"):
            for el in list(getattr(self.spec, coll, [])):
                if getattr(el, "name", "").startswith(prefix):
                    try:
                        mjutil.spec_delete(self.spec, el)
                    except Exception:
                        pass

    def _swap(self, model, data) -> None:
        _no_autoreset(model)
        # a recompile builds every actuator powered: one that was unpowered stays so (its
        # gain and bias as this model compiled them kept for re-powering); a removed
        # robot's are forgotten
        for name in list(self._unpowered):
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a < 0:
                del self._unpowered[name]
            else:
                self._unpower(model, a, name)
        if self.latch is not None:
            self.latch.restore(model, data)
        self.model, self.data = model, data
        self.version += 1

    def _unpower(self, model, a: int, name: str) -> None:
        self._unpowered[name] = (model.actuator_gainprm[a].copy(),
                                 model.actuator_biasprm[a].copy())
        model.actuator_gainprm[a][:] = 0.0
        model.actuator_biasprm[a][:] = 0.0

    def set_power(self, name: str, on: bool) -> None:
        """Unpower (on False) or re-power an actuator by full name. Unpowered, it applies
        no force -- its gain and bias are zero, so its joint moves only as the physics
        moves it, against the joint's own damping and friction -- and it stays so through
        recompiles until it is re-powered, with the gain and bias its model compiled.
        Its control target is kept either way."""
        def apply():
            m = self.model
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a < 0:
                raise KeyError(f"no actuator {name!r}")
            if not on and name not in self._unpowered:
                self._unpower(m, a, name)
            elif on and name in self._unpowered:
                gain, bias = self._unpowered.pop(name)
                m.actuator_gainprm[a][:] = gain
                m.actuator_biasprm[a][:] = bias
        self.call(apply)

    def powered(self, name: str) -> bool:
        """Whether an actuator (full name) is powered (see set_power)."""
        return name not in self._unpowered

    # ------------------------------------------------------------------ names

    def robot_elements(self, inst: Instance, kind):
        """[(local name, id)] of the robot's elements of a kind, in model order."""
        m = self.model
        count = {mujoco.mjtObj.mjOBJ_JOINT: m.njnt, mujoco.mjtObj.mjOBJ_ACTUATOR: m.nu,
                 mujoco.mjtObj.mjOBJ_CAMERA: m.ncam, mujoco.mjtObj.mjOBJ_SITE: m.nsite,
                 mujoco.mjtObj.mjOBJ_BODY: m.nbody, mujoco.mjtObj.mjOBJ_GEOM: m.ngeom}[kind]
        p = inst.prefix
        out = []
        for i in range(count):
            name = mujoco.mj_id2name(m, kind, i) or ""
            if name.startswith(p):
                out.append((name[len(p):], i))
        return out

    def robot_body_ids(self, inst: Instance) -> set:
        m = self.model
        return mjutil.subtree(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                   inst.prefix + inst.rm.root))

    # ------------------------------------------------------------------ physics loop

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="physics", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def call(self, fn, timeout: float = 10.0):
        """Run fn() on the physics thread between two steps, under the lock, and return
        its result. Samples taken this way are never delayed behind a burst of steps:
        a plain lock would let the stepping thread re-take it before a waiter wakes."""
        if threading.current_thread() is self._thread or self._thread is None \
                or not self._thread.is_alive():
            with self.lock:
                return fn()
        box = [threading.Event(), None, None]
        self._calls.put((fn, box))
        if not box[0].wait(timeout):
            raise TimeoutError("the physics thread did not answer")
        if box[2] is not None:
            raise box[2]
        return box[1]

    def set_ctrl(self, values: dict) -> None:
        """Actuator targets (full actuator name -> value) for the physics thread to apply
        before its next step. Never waits for the world lock: a wire streaming targets
        (100 Hz and more) through the plain lock queues behind the stepping thread, which
        re-takes it before a waiter wakes, and its commands then reach the physics late
        by up to the socket's backlog. A newer value for an actuator replaces one not yet
        applied."""
        if self._thread is None or not self._thread.is_alive():
            with self.lock:
                self._apply_ctrl(values)
            return
        with self._ctrl_lock:
            self._ctrl_pending.update(values)

    def _apply_ctrl(self, values: dict = None) -> None:
        """Under self.lock: write pending (or the given) actuator targets into data.ctrl,
        clamped to their ranges; names no longer in the model (a removed robot) are
        skipped."""
        if values is None:
            if not self._ctrl_pending:
                return
            with self._ctrl_lock:
                values, self._ctrl_pending = self._ctrl_pending, {}
        m = self.model
        for name, v in values.items():
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a < 0:
                continue
            v = float(v)
            if m.actuator_ctrllimited[a]:
                lo, hi = m.actuator_ctrlrange[a]
                v = min(max(v, lo), hi)
            self.data.ctrl[a] = v

    def snapshot(self) -> dict:
        """The configuration of the world now (small arrays, copied on the physics
        thread) for a `Mirror` to rebuild positions from, off the physics thread."""
        def take():
            d = self.data
            return {"model": self.model, "version": self.version, "qpos": d.qpos.copy(),
                    "mocap_pos": d.mocap_pos.copy(), "mocap_quat": d.mocap_quat.copy(),
                    "time": float(d.time), "stamp": time.time()}
        return self.call(take)

    def _serve_calls(self, block: float = 0.0) -> None:
        try:
            item = self._calls.get(timeout=block) if block > 0 else self._calls.get_nowait()
        except queue.Empty:
            return
        while item is not None:
            fn, box = item
            try:
                with self.lock:
                    box[1] = fn()
            except Exception as exc:
                box[2] = exc
            box[0].set()
            try:
                item = self._calls.get_nowait()
            except queue.Empty:
                item = None

    def _run(self) -> None:
        wall0 = time.monotonic()
        with self.lock:
            sim0 = self.data.time
        win_wall, win_sim, win_epoch = wall0, sim0, time.time()
        while not self._stop.is_set():
            now = time.monotonic()
            target = sim0 + (now - wall0)
            with self.lock:
                simt = self.data.time
            if target - simt > 0.25:
                # Cannot keep up: let simulated time fall behind rather than bursting to
                # catch up, and let the real-time factor say so. Judged before stepping: a
                # fast scene steps a second's backlog away in the 0.05 s below.
                wall0, sim0, target = now, simt, simt
            steps = 0
            while True:
                self._serve_calls()
                with self.lock:
                    d = self.data
                    if d.time >= target:
                        break
                    self._apply_ctrl()
                    # a few steps per call: MuJoCo releases the GIL while it steps, and
                    # fewer round trips through Python keep other threads from starving
                    # the physics (calls are still served every few milliseconds)
                    n = int(min(STEP_BATCH, max(1, math.ceil((target - d.time)
                                                                / self.model.opt.timestep))))
                    mujoco.mj_step(self.model, d, nstep=n)
                    if self.latch is not None:
                        self.latch.step(self.model, d)
                    why = _broken(self.model, d)
                if why:
                    self.log(f"error: {why}")
                    self._stop.set()
                    if self.on_broken is not None:
                        self.on_broken(why)
                    return
                steps += 1
                if steps >= 200:
                    break
                if time.monotonic() - now > 0.05:
                    break
            with self.lock:
                simt = self.data.time
            now = time.monotonic()
            if now - win_wall >= RTF_WINDOW_S:
                self.rtf = (simt - win_sim) / (now - win_wall)
                epoch = time.time()
                self.rtf_windows.append((win_epoch, epoch, self.rtf))
                if self.rtf < RTF_WARN:
                    self.log(f"warning: real-time factor {self.rtf:.2f} over the last "
                             f"{now - win_wall:.0f} s is below {RTF_WARN:.2f}; rates and "
                             "physical bounds are not met for this interval")
                win_wall, win_sim, win_epoch = now, simt, epoch
            with self.lock:
                ahead = self.data.time - (sim0 + (time.monotonic() - wall0))
            if ahead > 0:
                self._serve_calls(block=min(ahead, 0.005))
