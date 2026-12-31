#!/usr/bin/env python
"""The simulation process: one engine's scene, its physics, its rendering, its robots.

    python   simulation.py --engine molmospaces [--scene ithor:1] [--sim-port 9080]
    mjpython simulation.py --engine robocasa --mujoco        # MuJoCo window (macOS)

Started by `simulator/<engine>/run.sh start` (and `simulator/kitchen.sh start`). It loads
the scene alone, with no robot, and accepts on the local control port `--sim-port`:
spawn and removal requests from `spawn.sh`, the wire containers' command and sensor
traffic, and simulator-private requests (an offscreen render from a viewpoint, a robot's
joint and pose readings). It knows nothing of ROS. See simulator/README.md for the
protocol.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import queue
import secrets
import signal
import socket
import sys
import threading
import time
import traceback

import mujoco
import numpy as np

import mjutil
import placement as placement_mod
import protocol
import registry
import robot_model
import scenes
import sensors
import worktop_objects
from world import Instance, World

READY_PREFIX = "simulation ready"
#: render threads of the camera streams, shared by all of them (Simulation.camera_pool)
CAMERA_RENDER_THREADS = 6
#: renders a camera group may have in flight at once: a render takes longer than a 30 Hz
#: period on a loaded host, and the next one starts while it finishes
CAMERA_RENDERS_IN_FLIGHT = 2
#: the camera pool's offscreen buffer, larger than every recorded camera: a frame smaller
#: than the buffer is the same as in a buffer of its own size, and a stream larger than it
#: grows it, rebuilding every thread's context (seconds without frames for the others)
CAMERA_BUFFER = (1280, 720)


def camera_geometry(model, cid: int) -> tuple:
    """What a model camera's render depends on: two cameras with the same render the same
    frame at the same instant."""
    fields = ("cam_mode", "cam_pos", "cam_quat", "cam_poscom0", "cam_pos0", "cam_mat0",
              "cam_projection", "cam_orthographic", "cam_fovy", "cam_ipd", "cam_resolution", "cam_sensorsize",
              "cam_intrinsic")
    bodies = tuple(model.body(int(b)).name if b >= 0 else None
                   for b in (model.cam_bodyid[cid], model.cam_targetbodyid[cid]))
    return bodies + tuple(tuple(np.atleast_1d(getattr(model, f)[cid]).tolist())
                          for f in fields if hasattr(model, f))


class CameraGroup(dict):
    """Camera streams of one camera geometry, size and rate: one schedule (`next`,
    `period`), renders in flight (`busy`), last frame sent (`last`), its `members`
    {sub id: stream}."""

    def __init__(self, key, period: float):
        super().__init__(kind="camera", period=period, next=time.monotonic(), busy=0, last=0.0)
        self.key = key
        self.members: dict[int, dict] = {}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- connections


class Conn:
    """One control-port connection, with a writer thread so a slow reader never blocks
    the physics or the sampler. Samples of a stream are dropped, oldest first, when the
    reader falls behind (never queued without bound)."""

    def __init__(self, server, sock, addr):
        self.server = server
        self.sock = sock
        self.addr = addr
        self.id = next(server.conn_ids)
        self.instance: Instance | None = None      # the robot this conn leases (spawn)
        self.wire_of: Instance | None = None       # the robot this wire serves
        self.outq: queue.Queue = queue.Queue()
        self.pending_samples: dict[int, int] = {}
        self.plock = threading.Lock()
        self.subs: dict[int, dict] = {}
        self.closed = threading.Event()
        self.writer = threading.Thread(target=self._write, daemon=True, name=f"conn{self.id}-w")
        self.writer.start()

    def send(self, header, payload=None, sub=None):
        if self.closed.is_set():
            return
        if sub is not None:
            with self.plock:
                n = self.pending_samples.get(sub, 0)
                if n >= 2:
                    return  # the reader is behind: drop this sample
                self.pending_samples[sub] = n + 1
        self.outq.put((header, payload, sub))

    def _write(self):
        while True:
            item = self.outq.get()
            if item is None:
                return
            header, payload, sub = item
            try:
                protocol.send(self.sock, header, payload)
            except OSError:
                self.close()
                return
            finally:
                if sub is not None:
                    with self.plock:
                        self.pending_samples[sub] = max(0, self.pending_samples.get(sub, 1) - 1)

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.outq.put(None)


def _staging_row(st) -> dict:
    """A staging (`worktop_objects.Staging`) as the control port names it: `staged` {name:
    {body, pos, quat}}, `cleared` (body names) and `frame`, the spot the objects are
    staged at ({xy, z: the top face, yaw}); empty for none."""
    if st is None:
        return {"staged": {}, "cleared": [], "frame": None}
    x, y, z = st.frame_pos
    return {"staged": {n: {"body": worktop_objects.BODIES[n], "pos": p, "quat": q}
                       for n, (p, q) in st.poses().items()},
            "cleared": list(st.cleared),
            "frame": {"xy": [x, y], "z": z - worktop_objects.FRAME_ABOVE_SURFACE,
                      "yaw": st.yaw}}


# ---------------------------------------------------------------- the server


class Simulation:
    def __init__(self, args):
        self.args = args
        self.engine = args.engine
        self.objects = getattr(args, "objects", None)     # a task set in place of the six
        self.conn_ids = itertools.count(1)
        self.sub_ids = itertools.count(1)
        self.conns: dict[int, Conn] = {}
        self.clock = threading.Lock()          # admission and connection bookkeeping
        self.starting: str | None = None       # the id whose startup is in progress
        self.shutdown_event = threading.Event()
        self.exit_code = 0
        self.world: World | None = None
        self.surfaces = None
        self.renders = None
        # the camera streams' render threads (`camera_pool`) and their render groups:
        # streams of one camera geometry, size and rate share a render (`CameraGroup`)
        self.camera_renders = None
        self.camera_groups: dict[tuple, CameraGroup] = {}
        self.listener = None

    # -------------------------------------------------------------- startup

    def bind(self):
        port = self.args.sim_port
        taken = None
        # A port someone listens on (any interface) refuses the start. SO_REUSEADDR only
        # lets a restart bind over the TIME_WAIT leftovers of a simulation just ended.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            taken = "something accepts connections there"
        probe.close()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if taken is None:
            try:
                s.bind(("127.0.0.1", port))
            except OSError as exc:
                taken = exc.strerror
        if taken is not None:
            raise SystemExit(f"error: --sim-port {port} is already in use ({taken}); is a "
                             "simulation already running there?")
        s.listen(64)
        self.listener = s

    def load(self):
        t0 = time.time()
        try:
            scene = scenes.load(self.engine, self.args.scene)
        except scenes.SceneError as exc:
            raise SystemExit(f"error: {exc}")
        self.world = World(scene, log=log)
        self.world.on_broken = self._broken
        m = self.world.model
        log(f"{scene.name} on {self.engine}: {m.nbody} bodies, {m.ngeom} geoms, "
            f"{m.nmesh} meshes, {m.nlight} lights ({time.time() - t0:.1f} s)")
        t1 = time.time()
        with self.world.lock:
            # the survey reads the bare scene as loaded, whatever the physics does later
            bare = copy.copy(self.world.data)
            facts = scene.survey_facts(self.world.model, bare)
            self.surfaces = placement_mod.SceneSurfaces(self.world.model, bare,
                                                         self.world.scene.geomgroup, facts=facts)
        wt = self.surfaces.worktop
        log(f"floor at z {self.surfaces.floor_z:.3f}; worktop: "
            + (json.dumps(wt.describe()) if wt else "none") + f" ({time.time() - t1:.1f} s)")
        self._stage_worktop_objects(wt)
        self.renders = sensors.RenderPool(self.world, threads=3)
        self.world.start()
        threading.Thread(target=self._accept, daemon=True, name="accept").start()
        threading.Thread(target=self._sampler, daemon=True, name="sampler").start()

    def _stage_worktop_objects(self, wt) -> None:
        """The six worktop objects are part of the scene (spec §2.2), whatever robots come:
        staged at the first of the reference survey's spots where all six stand on the
        surface, clear of the scene, with the loose scene objects in their working area
        cleared (`placement.stage_objects`; no robot takes part). A scene with no worktop
        has none. One with a worktop does not start when their meshes are missing (the
        message names `run.sh setup`); a worktop with no clear spot for them among the
        survey's first 40 starts without them, saying so. A task set (`--objects`) was asked
        for: without a worktop, or a clear spot on it, the simulation does not start."""
        if wt is None:
            if self.objects:
                raise SystemExit(f"error: --objects {self.objects}: the scene has no worktop")
            return
        t0 = time.time()
        try:
            staging = placement_mod.stage_objects(self.world, self.surfaces)
            self.world.stage_scene(staging)
        except worktop_objects.AssetsMissing as exc:
            raise SystemExit(f"error: the worktop objects cannot be staged: {exc}")
        except placement_mod.Refused as exc:
            if self.objects:
                raise SystemExit(f"error: --objects {self.objects} cannot be staged: {exc}")
            log(f"no worktop objects staged: {exc}")
            return
        x, y, z = staging.frame_pos
        log(f"worktop objects staged: {', '.join(worktop_objects.OBJECTS)} at ({x:.3f}, "
            f"{y:.3f}) z {z - worktop_objects.FRAME_ABOVE_SURFACE:.3f}, heading "
            f"{math.degrees(staging.yaw):.1f} deg; scene objects cleared from their area: "
            f"{', '.join(staging.cleared) or 'none'} ({time.time() - t0:.1f} s)")

    def ready_line(self) -> str:
        return (f"{READY_PREFIX}: engine {self.engine}, scene {self.world.scene.name}, "
                + (f"objects {self.objects}, " if self.objects else "") +
                f"sim-port {self.args.sim_port}, "
                f"{'window' if self.args.mujoco else 'headless'}")

    # -------------------------------------------------------------- accept/read

    def _accept(self):
        while not self.shutdown_event.is_set():
            try:
                sock, addr = self.listener.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn = Conn(self, sock, addr)
            with self.clock:
                self.conns[conn.id] = conn
            threading.Thread(target=self._serve, args=(conn,), daemon=True,
                             name=f"conn{conn.id}").start()

    def _serve(self, conn: Conn):
        try:
            while not conn.closed.is_set():
                header, payload = protocol.recv(conn.sock)
                op = header.get("op")
                rid = header.get("id")
                try:
                    handler = getattr(self, f"op_{op}", None)
                    if handler is None:
                        raise ValueError(f"unknown op {op!r}")
                    result = handler(conn, header, payload)
                    if rid is not None:
                        if isinstance(result, tuple):
                            conn.send(dict(result[0], id=rid, ok=True), result[1])
                        else:
                            conn.send(dict(result or {}, id=rid, ok=True))
                except Exception as exc:  # every failure is answered, never fatal
                    if not isinstance(exc, (ValueError, KeyError, placement_mod.Refused,
                                            robot_model.ModelError, registry.RegistryError,
                                            worktop_objects.AssetsMissing)):
                        traceback.print_exc()
                    if rid is not None:
                        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                        conn.send({"id": rid, "ok": False, "error": str(msg)})
        except (ConnectionError, OSError, protocol.ProtocolError, ValueError):
            pass
        finally:
            self._dropped(conn)

    def _dropped(self, conn: Conn):
        conn.close()
        with self.clock:
            self.conns.pop(conn.id, None)
            for sid, sub in list(conn.subs.items()):
                self._leave_group(sid, sub)
            conn.subs.clear()
        inst = conn.instance
        if inst is not None and not self.shutdown_event.is_set():
            # The spawn that owned this robot is gone (ended, failed or killed):
            # remove its robot and release its id, ports and placement.
            self._remove(inst, reason="its spawn ended" if inst.state == "running"
                         else "its startup ended")
        if conn.wire_of is not None:
            with self.clock:
                if conn in conn.wire_of.wires:
                    conn.wire_of.wires.remove(conn)

    # -------------------------------------------------------------- robot lifecycle

    def _instance(self, rid: str) -> Instance:
        inst = self.world.robots.get(rid)
        if inst is None:
            raise KeyError(f"no robot {rid!r} in this simulation "
                           f"(spawned: {', '.join(self.world.robots) or 'none'})")
        return inst

    def _remove(self, inst: Instance, reason: str):
        with self.clock:
            if self.starting == inst.id:
                self.starting = None
            wires = list(inst.wires)
            inst.wires.clear()
        removed = self.world.remove(inst.id)
        for w in wires:
            w.send({"event": "removed", "robot": inst.id, "reason": reason})
            threading.Timer(0.2, w.close).start()
        if removed is not None:
            log(f"robot {inst.id} removed ({reason})")

    def op_hello(self, conn, h, p):
        wt = self.surfaces.worktop
        with self.world.lock:
            t = float(self.world.data.time)
        return {"engine": self.engine, "scene": self.world.scene.name, "sim_time": t,
                "sim_port": self.args.sim_port, "window": bool(self.args.mujoco),
                "floor_z": self.surfaces.floor_z,
                "worktop": wt.describe() if wt else None,
                "robots": self._robot_rows(), "starting": self.starting,
                "rtf": round(self.world.rtf, 3)}

    def _robot_rows(self):
        rows = []
        for inst in list(self.world.robots.values()):
            rows.append({"id": inst.id, "state": inst.state, "placement": inst.placement,
                         "xyz": [round(float(v), 4) for v in inst.xyz],
                         "yaw": round(float(inst.yaw), 4), "ports": list(inst.ports),
                         "prefix": inst.prefix, **self._staging_of(inst)})
        return rows

    def _staging_of(self, inst) -> dict:
        """The worktop objects an arm stands among, as staged (`staged`: {name: {body,
        pos, quat}}), and every scene object that stays cleared for them (`cleared`: body
        names). For an arm placed away from the scene's staging spot, the six objects are
        the scene's, moved to it: what the scene cleared for them at start stays cleared
        while they stand around the arm, so it comes first, then what was cleared for the
        arm (which alone returns when the arm is removed)."""
        st = inst.staging
        if st is None and inst.info.get("at_scene_objects"):
            st = self.world.scene_staging
        row = _staging_row(st)
        scene = self.world.scene_staging
        if inst.staging is not None and scene is not None:
            at_start = list(scene.cleared)
            row["cleared"] = at_start + [n for n in row["cleared"] if n not in at_start]
        return row

    def op_robots(self, conn, h, p):
        return {"robots": self._robot_rows(), "starting": self.starting}

    def op_rtf(self, conn, h, p):
        """The real-time factor of every completed 10 s window that ended at or after
        `since` (epoch seconds): `windows` [[wall start, wall end, rtf], ...], oldest first,
        and `window_s`. A check of rates or physical bounds over an interval asks this, and
        claims nothing for an interval a window below 0.90 overlaps (spec §3 Timing)."""
        since = float(h.get("since", 0.0))
        import world as world_mod

        return {"rtf": round(self.world.rtf, 3), "window_s": world_mod.RTF_WINDOW_S,
                "warn_below": world_mod.RTF_WARN,
                "windows": [[t0, t1, round(r, 3)] for t0, t1, r in list(self.world.rtf_windows)
                            if t1 >= since]}

    @staticmethod
    def _chosen_place(h):
        """The request's chosen place, `at` [x, y, heading (rad)] on the worktop, or None."""
        at = h.get("at")
        if at is None:
            return None
        if h.get("placement", "worktop") != "worktop":
            raise ValueError("refused: a place is chosen on the worktop only")
        if not (isinstance(at, (list, tuple)) and len(at) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in at)):
            raise ValueError(f"refused: a place is [x, y, heading], not {at!r}")
        return [float(v) for v in at]

    def _admission(self, rid, where, ports, at=None):
        """Refusals that need no model: duplicate id, busy startup, reserved ports and an
        occupied worktop (unless the place on it is chosen). Called with self.clock held."""
        if rid in self.world.robots:
            raise ValueError(f"refused: robot {rid!r} is already spawned in this "
                             f"simulation ({self.world.robots[rid].state}); end that "
                             "spawn first")
        if self.starting is not None:
            raise ValueError(f"refused: another spawn ({self.starting}) is starting "
                             "up; try again once it is ready")
        for other in self.world.robots.values():
            clash = set(ports) & set(other.ports)
            if clash:
                raise ValueError(f"refused: port {sorted(clash)[0]} is reserved by "
                                 f"the running {other.id}")
        if where == "worktop":
            if self.surfaces.worktop is None:
                raise ValueError("placement refused: this scene has no worktop ("
                                 + placement_mod.NO_WORKTOP + ")")
            holder = next((o.id for o in self.world.robots.values()
                           if o.placement == "worktop"), None)
            if holder and at is None:
                raise ValueError(f"placement refused: the worktop already holds {holder}; "
                                 "an arm joins it only at a chosen place (--at)")

    def op_precheck(self, conn, h, p):
        """The admission checks of `spawn`, reserving nothing (spawn.sh asks before it
        spends time building wire images)."""
        try:
            registry.get(h.get("robot", ""))
        except registry.RegistryError as exc:
            raise ValueError(str(exc))
        with self.clock:
            self._admission(h.get("robot", ""), h.get("placement", "worktop"),
                            tuple(int(x) for x in h.get("ports", [])), self._chosen_place(h))
        return {}

    def op_spawn(self, conn, h, p):
        rid = h.get("robot", "")
        where = h.get("placement", "worktop")
        ports = tuple(int(x) for x in h.get("ports", []))
        at = self._chosen_place(h)
        if conn.instance is not None:
            raise ValueError("this connection already holds a spawn")
        try:
            robot = registry.get(rid)
        except registry.RegistryError as exc:
            raise ValueError(str(exc))
        with self.clock:
            self._admission(rid, where, ports, at)
            self.starting = rid
        try:
            rm = robot_model.load(robot)
            prefix = f"{rid}/"
            t0 = time.time()
            pl = placement_mod.place(self.world, self.surfaces, rm, where, robot.mobile, prefix) \
                if at is None else placement_mod.place_at(self.world, self.surfaces, rm, at, prefix)
            inst = Instance(id=rid, rm=rm, prefix=prefix, placement=where, xyz=pl.xyz,
                            yaw=pl.yaw, ports=ports, token=secrets.token_hex(8))
            inst.info["at_scene_objects"] = pl.at_scene_objects
            with self.clock:
                if conn.closed.is_set():
                    raise ValueError("spawn connection closed during startup")
                self.world.add(inst, staging=pl.staging)
                conn.instance = inst
            log(f"robot {rid} added: {pl.report[0]} ({time.time() - t0:.1f} s)")
        except Exception:
            with self.clock:
                if self.starting == rid:
                    self.starting = None
            raise
        return {"robot": rid, "token": inst.token, "prefix": prefix,
                "xyz": [float(v) for v in inst.xyz], "yaw": float(inst.yaw),
                "surface_z": pl.surface_z, "placement": where, **self._staging_of(inst)}

    def op_commit(self, conn, h, p):
        inst = conn.instance
        if inst is None:
            raise ValueError("no spawn on this connection")
        with self.clock:
            inst.state = "running"
            if self.starting == inst.id:
                self.starting = None
        log(f"robot {inst.id} running on port(s) {', '.join(map(str, inst.ports))}")
        return {}

    def op_remove(self, conn, h, p):
        inst = conn.instance
        if inst is None:
            raise ValueError("no spawn on this connection")
        conn.instance = None
        self._remove(inst, reason=h.get("reason", "its spawn ended"))
        return {}

    def op_wire(self, conn, h, p):
        """A wire container attaches to the robot whose spawn token it carries."""
        tok = h.get("token")
        for inst in list(self.world.robots.values()):
            if inst.token == tok:
                conn.wire_of = inst
                with self.clock:
                    inst.wires.append(conn)
                return {"robot": inst.id, "describe": self._describe(inst)}
        raise ValueError("unknown spawn token (the robot is gone)")

    # -------------------------------------------------------------- model facts

    def _describe(self, inst) -> dict:
        w = self.world
        m = w.model
        joints, acts, cams, sites = [], [], [], []
        with w.lock:
            for name, j in w.robot_elements(inst, mujoco.mjtObj.mjOBJ_JOINT):
                joints.append({"name": name, "type": int(m.jnt_type[j]),
                               "range": [float(x) for x in m.jnt_range[j]],
                               "limited": bool(m.jnt_limited[j])})
            for name, a in w.robot_elements(inst, mujoco.mjtObj.mjOBJ_ACTUATOR):
                kind = "position" if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE \
                    and m.actuator_biasprm[a][1] != 0 else \
                    ("velocity" if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                     and m.actuator_biasprm[a][2] != 0 else "motor")
                acts.append({"name": name, "kind": kind,
                             "ctrlrange": [float(x) for x in m.actuator_ctrlrange[a]],
                             "limited": bool(m.actuator_ctrllimited[a])})
            for name, c in w.robot_elements(inst, mujoco.mjtObj.mjOBJ_CAMERA):
                res = [int(x) for x in m.cam_resolution[c]] if hasattr(m, "cam_resolution") else [0, 0]
                cams.append({"name": name, "fovy": float(m.cam_fovy[c]), "resolution": res})
            for name, s in w.robot_elements(inst, mujoco.mjtObj.mjOBJ_SITE):
                sites.append(name)
        return {"joints": joints, "actuators": acts, "cameras": cams, "sites": sites,
                "root": inst.rm.root, "floating": inst.rm.floating,
                "timestep": float(m.opt.timestep)}

    def op_describe(self, conn, h, p):
        return self._describe(self._instance(h["robot"]))

    # -------------------------------------------------------------- readings, render

    def op_readings(self, conn, h, p):
        """A spawned robot's joint and pose readings (simulator-private)."""
        inst = self._instance(h["robot"])
        w = self.world
        with w.lock:
            joints = sensors.joint_readings(w, inst)
            base = sensors.base_reading(w, inst)
            bodies = {}
            for name, b in w.robot_elements(inst, mujoco.mjtObj.mjOBJ_BODY):
                bodies[name] = sensors.body_pose(w, b)
            sites = sensors.site_readings(w, inst, [n for n, _ in w.robot_elements(
                inst, mujoco.mjtObj.mjOBJ_SITE)])
            ctrl = {name: float(w.data.ctrl[a]) for name, a in
                    w.robot_elements(inst, mujoco.mjtObj.mjOBJ_ACTUATOR)}
            t = float(w.data.time)
        return {"robot": inst.id, "stamp": time.time(), "sim_time": t,
                "joints": {k: {"position": v[0], "velocity": v[1], "effort": v[2]}
                           for k, v in joints.items()},
                "base": base, "bodies": bodies, "sites": sites, "ctrl": ctrl}

    def op_bodies(self, conn, h, p):
        """World poses of named bodies (scene objects included), each with the positions of
        its hinge and slide joints (`joints` {name: rad or m}) where it has any; and, where
        the scene has a charging plug, whether it is in the phone's port (`seated`)."""
        w = self.world
        out = {}
        with w.lock:
            for name in h.get("names", []):
                b = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if b >= 0:
                    out[name] = sensors.body_pose(w, b)
                    joints = {w.model.joint(j).name: float(w.data.qpos[w.model.jnt_qposadr[j]])
                              for j in range(w.model.body_jntadr[b],
                                             w.model.body_jntadr[b] + w.model.body_jntnum[b])
                              if w.model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,
                                                         mujoco.mjtJoint.mjJNT_SLIDE)}
                    if joints:
                        out[name]["joints"] = joints
            t = float(w.data.time)
            latch = {} if w.latch is None else {"seated": w.latch.seated}
        return {"bodies": out, "sim_time": t, **latch}

    def op_scene(self, conn, h, p):
        """Scene facts: model counts, the scene-only portion, bodies with free joints."""
        w = self.world
        with w.lock:
            m = w.model
            free = []
            for j in range(m.njnt):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    b = m.jnt_bodyid[j]
                    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
                    if not any(name.startswith(r.prefix) for r in w.robots.values()):
                        free.append(name)
            staging = {r.id: self._staging_of(r) for r in w.robots.values()
                       if r.staging is not None or r.info.get("at_scene_objects")}
            if w.scene_staging is not None:
                staging["scene"] = _staging_row(w.scene_staging)
            return {"nbody": m.nbody, "ngeom": m.ngeom, "nmesh": m.nmesh, "nq": m.nq,
                    "nu": m.nu, "ncam": m.ncam, "nlight": m.nlight,
                    "scene_nbody": w.scene_nbody, "scene_ngeom": w.scene_ngeom,
                    "free_bodies": free, "staging": staging,
                    "floor_z": self.surfaces.floor_z,
                    "worktop": self.surfaces.worktop.describe() if self.surfaces.worktop else None,
                    "sim_time": float(w.data.time), "rtf": round(w.rtf, 3),
                    "timestep": float(m.opt.timestep)}

    def _frame_robot(self, rid: str, elevation: float = -30.0) -> dict:
        """A free-camera viewpoint that shows the whole robot -- and the objects staged
        with it -- with an unobstructed line of sight: looking at their bounding-box centre
        from in front of the robot, trying azimuths and distances until the ray from the
        robot to the eye is clear."""
        inst = self._instance(rid)
        w = self.world

        def pick():
            m, d = w.model, w.data
            own = w.robot_body_ids(inst)
            pts = [d.xpos[b] for b in own]
            if inst.staging is not None or inst.info.get("at_scene_objects"):
                for body in worktop_objects.BODIES.values():
                    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
                    if b >= 0:
                        pts.append(d.xpos[b])
                # the objects' engine models (their geoms) are on the bodies inside them
                own = own | set(worktop_objects.staged_bodies(m))
            lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
            centre = (lo + hi) / 2
            size = max(float(np.linalg.norm(hi - lo)), 0.25)
            root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, inst.prefix + inst.rm.root)
            R = d.xmat[root].reshape(3, 3)
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            gid = np.zeros(1, np.int32)
            best = None
            for dist in (max(0.9, 2.2 * size), max(0.7, 1.6 * size), 0.6):
                for daz in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                    az = yaw + daz
                    el = math.radians(elevation)
                    back = np.array([math.cos(math.radians(az)) * math.cos(el),
                                     math.sin(math.radians(az)) * math.cos(el),
                                     -math.sin(el)])
                    # clear from the robot's centre out to the eye (and a little beyond),
                    # looking past the robot's own geometry
                    origin, travelled, exclude = centre.copy(), 0.0, root
                    blocked = False
                    for _ in range(12):
                        hit = mujoco.mj_ray(m, d, origin, back, None, 1, exclude, gid)
                        if hit < 0 or travelled + hit >= dist + 0.15:
                            break
                        if m.geom_bodyid[gid[0]] in own:
                            exclude = int(m.geom_bodyid[gid[0]])
                            origin = origin + back * (hit + 1e-4)
                            travelled += hit + 1e-4
                            continue
                        blocked = True
                        break
                    if not blocked:
                        return {"lookat": [float(x) for x in centre], "distance": dist,
                                "azimuth": az + 180.0, "elevation": elevation}
                    free = travelled + hit
                    if best is None or free > best[0]:
                        best = (free, {"lookat": [float(x) for x in centre],
                                       "distance": max(0.3, free - 0.1),
                                       "azimuth": az + 180.0, "elevation": elevation})
            # nowhere fully clear: the direction with the longest clear line, inside it
            return best[1]

        return w.call(pick)

    def op_render(self, conn, h, p):
        """An offscreen render of the scene from a viewpoint (simulator-private)."""
        width, height = int(h.get("width", 1280)), int(h.get("height", 720))
        fmt = h.get("format", "png")
        view = h.get("view") or {}
        if view.get("frame_robot"):
            view = self._frame_robot(view["frame_robot"], float(view.get("elevation", -30.0)))
        job = sensors.RenderJob(view, width, height, rgb=fmt in ("png", "rgb"),
                                depth=fmt == "depth")
        res = self.renders.render_sync(job)
        meta = {"width": width, "height": height, "format": fmt, "stamp": res["stamp"],
                "sim_time": res["sim_time"]}
        if fmt == "png":
            return meta, sensors.png_bytes(res["rgb"])
        if fmt == "rgb":
            return meta, res["rgb"].tobytes()
        return meta, res["depth"].tobytes()

    # -------------------------------------------------------------- wire traffic

    def _wire(self, conn) -> Instance:
        if conn.wire_of is None:
            raise ValueError("not a wire connection")
        return conn.wire_of

    def op_ctrl(self, conn, h, p):
        """Set actuator targets by actuator (joint) name, in the actuator's units. Unknown
        names are refused at once; the targets reach the physics before its next step
        (World.set_ctrl), without this connection waiting for the world lock."""
        inst = self._wire(conn)
        pre = inst.prefix
        m = self.world.model
        values = {}
        for name, v in (h.get("values") or {}).items():
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, pre + name) < 0:
                raise KeyError(f"no actuator {name!r}")
            values[pre + name] = float(v)
        self.world.set_ctrl(values)
        return {}

    def op_power(self, conn, h, p):
        """Unpower (`on` false) or re-power one actuator by name: unpowered, it applies no
        force until it is powered again (World.set_power) -- a servo whose torque is off.
        Its control target is kept."""
        inst = self._wire(conn)
        self.world.set_power(inst.prefix + h["actuator"], bool(h["on"]))
        return {}

    def op_subscribe(self, conn, h, p):
        """A periodic stream to this connection: `state`, `camera` or `lidar`."""
        inst = self._wire(conn) if conn.wire_of is not None else self._instance(h["robot"])
        kind = h["stream"]
        rate = float(h["rate"])
        if rate <= 0:
            raise ValueError("rate must be positive")
        sub = {"kind": kind, "period": 1.0 / rate, "next": time.monotonic(), "inst": inst,
               "conn": conn, "params": h, "busy": 0, "last": 0.0}
        if kind == "camera":
            cam = f"{inst.prefix}{h['camera']}"
            cid = mujoco.mj_name2id(self.world.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            if cid < 0:
                raise KeyError(f"no camera {h['camera']!r} on {inst.id}")
            size = (int(h["width"]), int(h["height"]))
            key = (camera_geometry(self.world.model, cid), size, sub["period"])
            self.camera_pool().fit(*size)
        elif kind not in ("state", "lidar"):
            raise ValueError(f"unknown stream {kind!r}")
        sid = next(self.sub_ids)
        with self.clock:
            if kind == "camera":
                # Streams of one camera geometry, size and rate (the D405's colour and depth
                # cameras are one lens in the model) share a group's schedule and render: a
                # frame of the group is each member's frame of that instant, pixel for pixel
                # what a render of its own camera would give. A new stream's first frame is
                # the group's next, at most a period away; a new group's comes at once.
                group = self.camera_groups.get(key)
                if group is None:
                    group = self.camera_groups[key] = CameraGroup(key, sub["period"])
                group.members[sid] = sub
                sub["group"] = group
            conn.subs[sid] = sub
        return {"sub": sid}

    def camera_pool(self) -> sensors.RenderPool:
        """The camera streams' render threads, shared by every stream: a thread builds its
        GL context at its first frame, and no more threads render than frames are in flight
        at once (CAMERA_RENDERS_IN_FLIGHT per group), so the contexts -- each holds the
        whole world's meshes and textures and the scene's shadow map, 1 GiB on iTHOR -- are
        built once for all streams, not for each."""
        with self.clock:
            if self.camera_renders is None:
                self.camera_renders = sensors.RenderPool(self.world, threads=CAMERA_RENDER_THREADS,
                                                         max_size=CAMERA_BUFFER)
            return self.camera_renders

    def _leave_group(self, sid, sub) -> None:
        """Under self.clock: the stream `sid` leaves its render group (camera streams)."""
        group = sub.get("group")
        if group is None:
            return
        group.members.pop(sid, None)
        if not group.members and self.camera_groups.get(group.key) is group:
            del self.camera_groups[group.key]

    def op_unsubscribe(self, conn, h, p):
        """Ends one of this connection's streams (`sub`, as `subscribe` answered it): a
        driver that streams only while its own subscribers listen (the Astra's lazy
        pipeline) stops the rendering with it. A sample already in flight may still
        arrive."""
        with self.clock:
            sub = conn.subs.pop(int(h["sub"]), None)
            if sub is not None:
                self._leave_group(int(h["sub"]), sub)
        if sub is None:
            raise KeyError(f"no stream {h['sub']!r} on this connection")
        return {}

    def _sampler(self):
        """Fires every due subscription at its rate, by elapsed wall time; camera streams
        by their render group."""
        while not self.shutdown_event.is_set():
            now = time.monotonic()
            nxt = now + 0.01
            with self.clock:
                subs = [(sid, s) for c in self.conns.values() for sid, s in c.subs.items()
                        if not c.closed.is_set() and s["kind"] != "camera"]
                groups = list(self.camera_groups.values())
            due = [(sid, s) for sid, s in subs] + [(None, g) for g in groups]
            for sid, s in due:
                if s["next"] <= now:
                    # a camera group may have CAMERA_RENDERS_IN_FLIGHT renders in flight;
                    # other streams are sampled synchronously
                    if s["busy"] < (CAMERA_RENDERS_IN_FLIGHT if sid is None else 1):
                        try:
                            if sid is None:
                                self._fire_camera(s)
                            else:
                                self._fire(sid, s)
                        except Exception as exc:
                            log(f"warning: stream {s['kind']} failed: {exc}")
                    s["next"] += s["period"]
                    if s["next"] < now - s["period"]:
                        s["next"] = now + s["period"]
                nxt = min(nxt, s["next"])
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, 0.01))

    def _fire_camera(self, group):
        """One render of a camera group, sent to each of its members: rgb if any member
        wants it, depth if any does; each member gets its own parts."""
        with self.clock:
            members = [(sid, s) for sid, s in group.members.items()
                       if not s["conn"].closed.is_set()]
        members = [(sid, s) for sid, s in members if s["inst"].id in self.world.robots]
        if not members:
            return
        _, first = members[0]
        prm0 = first["params"]
        width, height = int(prm0["width"]), int(prm0["height"])
        want_rgb = any(bool(s["params"].get("rgb", True)) for _, s in members)
        want_depth = any(bool(s["params"].get("depth", False)) for _, s in members)
        group["busy"] += 1

        def done(res, group=group):
            group["busy"] -= 1
            if isinstance(res, Exception):
                log(f"warning: camera render failed: {res}")
                return
            if res["stamp"] <= group["last"]:
                return  # overtaken by a newer frame: never send samples out of order
            group["last"] = res["stamp"]
            with self.clock:
                now_members = [(sid, s) for sid, s in group.members.items()]
            parts = {}
            for sid, s in now_members:
                prm = s["params"]
                rgb, depth = bool(prm.get("rgb", True)), bool(prm.get("depth", False))
                if (rgb and "rgb" not in res) or (depth and "depth" not in res):
                    continue  # joined after this render was asked for without its parts
                payload = []
                if rgb:
                    if "rgb" not in parts:
                        parts["rgb"] = res["rgb"].tobytes()
                    payload.append(parts["rgb"])
                if depth:
                    if "depth" not in parts:
                        parts["depth"] = res["depth"].tobytes()
                    payload.append(parts["depth"])
                s["conn"].send({"event": "sample", "sub": sid, "stamp": res["stamp"],
                                "sim_time": res["sim_time"], "width": width, "height": height,
                                "rgb": rgb, "depth": depth}, b"".join(payload), sub=sid)

        inst = first["inst"]
        self.camera_pool().submit(sensors.RenderJob(
            {"camera": f"{inst.prefix}{prm0['camera']}"}, width, height,
            rgb=want_rgb, depth=want_depth, callback=done))

    def _fire(self, sid, s):
        conn, inst, prm = s["conn"], s["inst"], s["params"]
        w = self.world
        if inst.id not in w.robots:
            return
        kind = s["kind"]
        if kind == "state":
            def sample():
                out = {"event": "sample", "sub": sid, "stamp": time.time(),
                       "sim_time": float(w.data.time)}
                if prm.get("joints", True):
                    out["joints"] = sensors.joint_readings(w, inst)
                if prm.get("gravcomp", False):
                    out["gravcomp"] = sensors.joint_gravcomp(w, inst)
                if prm.get("base", False):
                    out["base"] = sensors.base_reading(w, inst)
                if prm.get("sites"):
                    out["sites"] = sensors.site_readings(w, inst, prm["sites"])
                if prm.get("imu_sites"):
                    out["imu"] = sensors.site_readings(w, inst, prm["imu_sites"], imu=True)
                return out

            conn.send(w.call(sample), sub=sid)
        elif kind == "lidar":
            # The world is sampled now (a snapshot on the physics thread); the rays are
            # cast on this stream's own mirror of it, on its own thread.
            snap = w.snapshot()
            s["busy"] += 1

            def scan(snap=snap, s=s, sid=sid):
                try:
                    from world import Mirror

                    mirror = s.setdefault("mirror", Mirror())
                    m, d = mirror.update(snap)
                    if s.get("own_version") != snap["version"]:
                        s["own"] = mjutil.subtree(m, mujoco.mj_name2id(
                            m, mujoco.mjtObj.mjOBJ_BODY, inst.prefix + inst.rm.root))
                        s["own_version"] = snap["version"]
                    r = sensors.lidar_scan(m, d, inst, prm["site"],
                                           float(prm["angle_min"]), float(prm["angle_max"]),
                                           int(prm["samples"]), float(prm["range_min"]),
                                           float(prm["range_max"]), own=s["own"])
                    conn.send({"event": "sample", "sub": sid, "stamp": snap["stamp"],
                               "sim_time": snap["time"], "n": int(r.size)}, r.tobytes(),
                              sub=sid)
                except Exception as exc:
                    log(f"warning: lidar scan failed: {exc}")
                finally:
                    s["busy"] -= 1

            threading.Thread(target=scan, daemon=True, name="lidar").start()

    # -------------------------------------------------------------- shutdown

    def _broken(self, why: str):
        """The physics cannot go on (`world._broken`): end, non-zero, telling every spawn why.
        Called on the physics thread, which the shutdown must not wait for."""
        self.exit_code = 1
        threading.Thread(target=self.shutdown, args=(why,), daemon=True).start()

    def shutdown(self, reason: str):
        if self.shutdown_event.is_set():
            return
        self.shutdown_event.set()
        log(f"simulation ending: {reason}")
        with self.clock:
            conns = list(self.conns.values())
        for c in conns:
            c.send({"event": "shutdown", "reason": reason})
        time.sleep(0.3)
        for c in conns:
            c.close()
        try:
            self.listener.close()
        except OSError:
            pass
        if self.world is not None:
            self.world.stop()


# ---------------------------------------------------------------- viewer


# The window opens on the worktop's room from above, the scene overview; a scene without
# a worktop is framed whole.
OVERVIEW_DISTANCE = 14.0
OVERVIEW_AZIMUTH = 90.0
OVERVIEW_ELEVATION = -70.0


# The window's render thread puts its camera back to MuJoCo's default free camera when it
# finishes loading a model, some time after the load is handed over (longer for a bigger
# scene); for this long after each load, a camera found at that default is set back to
# the wanted one. A camera the user moved is never at it, so it is left alone.
CAMERA_WATCH_S = 10.0


# Under a ceiling (iTHOR rooms have one) the overview would show the roof: the eye then
# stays in the worktop's room, along the clearest of these lines of sight, short of what
# it would be behind by OVERVIEW_MARGIN.
OVERVIEW_FALLBACK_ELEVATIONS = (-70.0, -50.0, -35.0)
OVERVIEW_FALLBACK_AZIMUTHS = tuple(OVERVIEW_AZIMUTH + 45.0 * k for k in range(8))
OVERVIEW_MARGIN = 0.15


def _clear_distance(sim: Simulation, origin, azimuth: float, elevation: float) -> float:
    """How far the eye can go back from `origin` along azimuth/elevation (MuJoCo's free
    camera convention) before a visible geom is in the way; inf when nothing is."""
    w = sim.world
    az, el = math.radians(azimuth), math.radians(elevation)
    back = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    gg = np.zeros(6, np.uint8)
    gg[:len(w.scene.geomgroup)] = [int(g) for g in w.scene.geomgroup][:6]
    gid = np.zeros(1, np.int32)
    d = mujoco.mj_ray(w.model, w.data, np.asarray(origin, float), back, gg, 1, -1, gid)
    return math.inf if d < 0 else float(d)


def overview_camera(sim: Simulation) -> mujoco.MjvCamera:
    """The free camera of the scene overview: the worktop's room from 14 m above, or, when
    something (a ceiling) hides it from there, from as far back inside as can see it."""
    m = sim.world.model
    wt = sim.surfaces.worktop if sim.surfaces is not None else None
    if wt is None:
        return sensors.free_camera(m.stat.center, 1.5 * float(m.stat.extent),
                                   OVERVIEW_AZIMUTH, OVERVIEW_ELEVATION)
    cx, cy = wt.describe()["centroid"]
    top = (cx, cy, wt.z + 0.05)
    eye_from = (cx, cy, wt.z + 0.3)   # above the staged objects
    with sim.world.lock:
        if _clear_distance(sim, eye_from, OVERVIEW_AZIMUTH, OVERVIEW_ELEVATION) >= OVERVIEW_DISTANCE:
            return sensors.free_camera((cx, cy, sim.surfaces.floor_z), OVERVIEW_DISTANCE,
                                       OVERVIEW_AZIMUTH, OVERVIEW_ELEVATION)
        best = None
        for el in OVERVIEW_FALLBACK_ELEVATIONS:
            for az in OVERVIEW_FALLBACK_AZIMUTHS:
                d = min(_clear_distance(sim, eye_from, az, el), OVERVIEW_DISTANCE)
                if best is None or d > best[0] + 1e-6:
                    best = (d, az, el)
    d, az, el = best
    return sensors.free_camera(top, max(d - OVERVIEW_MARGIN, 0.5), az, el)


def set_camera(cam, want) -> None:
    cam.type = want.type
    cam.lookat[:] = want.lookat
    cam.distance = want.distance
    cam.azimuth = want.azimuth
    cam.elevation = want.elevation


def at_default_camera(model, cam) -> bool:
    """Whether `cam` is where MuJoCo's viewer puts it on loading `model`."""
    d = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, d)
    return (cam.type == d.type and np.allclose(cam.lookat, d.lookat, atol=1e-6)
            and all(abs(a - b) < 1e-6 for a, b in ((cam.distance, d.distance),
                                                    (cam.azimuth, d.azimuth),
                                                    (cam.elevation, d.elevation))))


class CameraKeeper:
    """The window's camera across model loads (spec §2.2: only the opening view is set; a
    spawn reloading the model keeps the camera where the user left it). The window resets
    its camera to MuJoCo's default free camera some time after each load; for
    CAMERA_WATCH_S after a load, a camera found at that default is put back to the wanted
    view -- the overview after the first load, the user's view (taken just before the
    reload) after every later one. A camera the user moved is never at the default, so it
    is left alone."""

    def __init__(self, opening, now: float):
        self.want, self.until = opening, now + CAMERA_WATCH_S

    def reloading(self, cam, now: float) -> None:
        """The model is about to be reloaded: keep the view the user has now."""
        self.want = sensors.free_camera(cam.lookat, cam.distance, cam.azimuth, cam.elevation)
        self.until = now + CAMERA_WATCH_S

    def settle(self, model, cam, now: float) -> None:
        """After the window's reset of a load (any frame): the wanted view back."""
        if now < self.until and at_default_camera(model, cam):
            set_camera(cam, self.want)


def run_viewer(sim: Simulation):
    """The MuJoCo window, on the main thread (mjpython on macOS). Closing it ends the
    simulation; a robot added or removed reloads the window's model in place."""
    from mujoco import viewer as mj_viewer

    w = sim.world
    with w.lock:
        handle = mj_viewer.launch_passive(w.model, w.data)
        version = w.version
    gg = w.scene.geomgroup
    with handle.lock():
        for i in range(6):
            handle.opt.geomgroup[i] = int(gg[i]) if i < len(gg) else 0
        # A scene solved by constraint island (RoboCasa, `scenes.solve_by_island`) would be
        # drawn island-coloured -- flat colours, no textures -- with this flag at its default
        handle.opt.flags[mujoco.mjtVisFlag.mjVIS_ISLAND] = 0
        # sites are markers, not surfaces (sensors.py draws none either)
        handle.opt.sitegroup[:] = 0
    # the opening view, then whatever view the user had when a robot reloads the model
    keeper = CameraKeeper(overview_camera(sim), time.monotonic())
    with handle.lock():
        set_camera(handle.cam, keeper.want)
    while handle.is_running() and not sim.shutdown_event.is_set():
        with w.lock:
            if w.version != version:
                sim_obj = handle._get_sim()
                if sim_obj is not None:
                    with handle.lock():
                        keeper.reloading(handle.cam, time.monotonic())
                    sim_obj.load(w.model, w.data, "")
                    handle._sim = (lambda s=sim_obj: s)
                version = w.version
            with handle.lock():
                keeper.settle(w.model, handle.cam, time.monotonic())
            handle.sync()
        time.sleep(1 / 60)
    handle.close()
    if not sim.shutdown_event.is_set():
        sim.shutdown("the MuJoCo window was closed")


# ---------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="simulation.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True, choices=sorted(scenes.ENGINES))
    ap.add_argument("--scene", default=None)
    ap.add_argument("--objects", default=None, choices=sorted(worktop_objects.set_names()))
    ap.add_argument("--sim-port", type=int, default=protocol.DEFAULT_SIM_PORT, dest="sim_port")
    ap.add_argument("--mujoco", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # Many threads (physics, sampler, renderers, connection writers) share the GIL; a
    # short switch interval keeps the periodic streams on time.
    sys.setswitchinterval(0.0005)
    try:
        scenes.parse(args.engine, args.scene)
    except scenes.SceneError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.objects:
        engines = worktop_objects.set_engines(args.objects)
        if args.engine not in engines:
            print(f"error: --objects: {args.objects} is made of {', '.join(engines)} models "
                  f"(--engine {next(iter(engines))}), not on the {args.engine} engine",
                  file=sys.stderr)
            return 2
        worktop_objects.set_objects(args.objects)
    sim = Simulation(args)
    sim.bind()

    def on_signal(signum, frame):
        sim.shutdown(f"signal {signal.Signals(signum).name}")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    try:
        sim.load()
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    print(sim.ready_line(), flush=True)
    if args.mujoco:
        run_viewer(sim)
    else:
        while not sim.shutdown_event.is_set():
            sim.shutdown_event.wait(0.5)
    # give spawns the shutdown event before the process goes
    time.sleep(0.2)
    return sim.exit_code


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
