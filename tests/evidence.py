#!/usr/bin/env python3
"""Workspace evidence (workspace spec §3): one case per recorded robot per engine.

    tests/evidence.sh                                   # every robot on both engines
    tests/evidence.sh --engine robocasa --robot ainex   # a subset (repeatable flags)
    tests/evidence.sh --index-only                      # rebuild evidences/index.{md,json}

A case starts the engine's default scene with `simulator/kitchen.sh start --engine <e>`
(and checks the simulation reports that scene), spawns the robot with `simulator/spawn.sh`
(mobile robots on the floor, arms on the worktop), and records into
`evidences/<engine>/<id>/`:

* `scene.png` -- an offscreen render of the simulation framing the robot in its scene; for
  an arm, also its six worktop objects, each checked to be in the picture (projected into
  the view and not hidden, by a depth render);
* `cam__<topic>.png` -- one frame of every camera not marked `optional` in the robot's
  interface file, taken off the vendor wire through rosbridge and decoded;
* `smoke.json` + `motion_<name>_{before,after}.png` -- the motion smoke run through the
  vendor wire with each robot's recorded command, one or more motions per recorded motion
  (workspace spec §3's list), judged by recorded feedback (or, where the interface
  publishes none, by readings from the simulation's control port) against the tolerances
  recorded in `robots_specs/<id>/ros*.yml`, and, where a record gives no figure, by the
  harness heuristics listed in HEURISTICS (and in the index);
* `fleet_<profile>.txt` -- `robot_console/python.sh -m robot_console.fleet --expect` for
  the console profile naming the robot, if any;
* `case.json` -- robot, engine, scene, placement, ports, readiness line, timestamps, host
  load, the worktop objects staged and the scene objects cleared for them, at start and for
  the arm (arms), per-item results
  and the verdict. Evidence collected while the simulation ran below real time (a completed
  10 s window below 0.90 overlapping the collection, from the control port's documented
  `rtf` operation asked since the collection's start; simulator spec §3 Timing) cannot
  claim the acceptance bounds and fails the case.

Independence (workspace spec §1.4): the smoke-run commands and bounds come from
`robots_specs/` (normative for the simulator); the console's verdict is its own exit
status. Nothing here imports either project; both are exercised as installed, over
rosbridge and the documented control port.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_io import (Latest, Rosbridge, SimPort, decode_image, png_bytes,  # noqa: E402
                         png_stats, wrap, yaw_of_quat_xyzw, yaw_of_wxyz)

REPO = Path(__file__).resolve().parent.parent
SPECS = REPO / "robots_specs"
SIM = REPO / "simulator"
CONSOLE = REPO / "robot_console"
#: The engines and their default scenes (simulator spec §2.1): a case runs on the default.
DEFAULT_SCENES = {"molmospaces": "ithor:1", "robocasa": "robocasa:1-1"}
ENGINES = list(DEFAULT_SCENES)
#: The worktop objects staged around an arm on the worktop (simulator spec Terms, §2.3).
WORKTOP_OBJECTS = ("apple", "plate", "bowl", "mug", "tomato", "egg")

# Harness heuristics: thresholds the harness judges by where the robot's record gives no
# figure. They are not recorded acceptance bounds; the index lists them (HEURISTICS).
#: reBot arm and gripper at rest: |velocity| on the recorded feedback below this, rad/s, and
#: moved less than STILL_RAD over STILL_WINDOW_S.
REST_SPEED_RADPS = 0.01
STILL_RAD = 0.002
STILL_WINDOW_S = 0.5
#: ROSMASTER arm and gripper still: every /CurrentAngle servo angle changes less than this,
#: deg, over 0.5 s.
SERVO_STILL_DEG = 0.5
#: AiNex head still: the servo position changes at most this many pulses over 0.25 s.
HEAD_STILL_PULSES = 1
#: How long a joint motion may take to settle: s after the command (arm and gripper), s
#: beyond the commanded move time (AiNex head).
SETTLE_S = 8.0
HEAD_SETTLE_MARGIN_S = 4.0
#: AiNex walk: a body height change over the walk above this, m, is a fall (the gait's stance
#: after the stop is not the recorded init pose, so the record's standing-height figure does
#: not apply there); at rest after the stop: travel from 1 s to 2 s after it below this, m.
WALK_FALL_M = 0.03
WALK_STILL_M = 0.01
#: AiNex action group: control-port joint readings every AG_SAMPLE_S s; at rest when no joint
#: of the init pose moves more than AG_STILL_RAD between readings for AG_QUIET_S s, after the
#: group's frames have played, within the frames' time plus AG_MARGIN_S s.
AG_SAMPLE_S = 0.1
AG_STILL_RAD = 0.002
AG_QUIET_S = 1.5
AG_MARGIN_S = 10.0
#: Pictures that are not flat: pixel standard deviation of the scene picture above, and of a
#: camera picture at least, these.
SCENE_MIN_STD = 5.0
CAMERA_MIN_STD = 2.0
#: A worktop object is shown when the depth render around its pixel reaches its origin less
#: this much nearer, m (the object's own surface in front of its origin).
OBJECT_DEPTH_MARGIN_M = 0.10

HEURISTICS = [
    f"reBot Arm B601-RS arm and gripper at rest: |velocity| on the recorded feedback < "
    f"{REST_SPEED_RADPS} rad/s and moved < {STILL_RAD} rad over {STILL_WINDOW_S} s",
    f"ROSMASTER X3 PLUS arm and gripper at rest: each /CurrentAngle servo angle changes < "
    f"{SERVO_STILL_DEG} deg over 0.5 s",
    f"AiNex head at rest: the servo position changes <= {HEAD_STILL_PULSES} pulse over 0.25 s",
    f"settling waits: {SETTLE_S:g} s after an arm or gripper command, the commanded move time "
    f"+ {HEAD_SETTLE_MARGIN_S:g} s for an AiNex head move",
    f"AiNex walk: a body height change over the walk > {WALK_FALL_M} m is a fall (the gait's "
    "stance after the stop is not the recorded init pose, so the record's standing-height "
    f"figure does not apply there); at rest after the stop: travel < {WALK_STILL_M} m from "
    "1 s to 2 s after it",
    f"AiNex action group at rest: no joint of the recorded init pose moves > {AG_STILL_RAD} rad "
    f"between control-port readings {AG_SAMPLE_S:g} s apart for {AG_QUIET_S:g} s, after the "
    f"group's frames have played and within their time + {AG_MARGIN_S:g} s",
    f"pictures are not flat: pixel standard deviation > {SCENE_MIN_STD:g} (scene picture), "
    f">= {CAMERA_MIN_STD:g} (camera picture)",
    f"a worktop object is shown when the depth render around its pixel reaches its origin "
    f"less {OBJECT_DEPTH_MARGIN_M} m",
]


# =========================================================================== registry


def registry() -> List[dict]:
    """Robots of the robot files robots_specs/<id>.md: id, name, kind."""
    out = []
    for p in sorted(SPECS.glob("*.md")):
        if p.name in ("high_level_spec.md", "SCHEMA.md"):
            continue
        text = p.read_text()
        m = re.search(r"\*\*Robot id:\*\*\s*`([^`]+)`", text)
        if not m:
            continue
        r = {"id": m.group(1), "name": text.splitlines()[0].lstrip("# ").strip()}
        k = re.search(r"\*\*Kind:\*\*\s*`([^`]+)`", text)
        r["kind"] = k.group(1) if k else None
        out.append(r)
    return out


def interface_file(rid: str) -> Path:
    for name in ("ros.yml", "ros2.yml"):
        if (SPECS / rid / name).exists():
            return SPECS / rid / name
    raise FileNotFoundError(f"no interface file for {rid}")


def interface(rid: str) -> dict:
    return yaml.safe_load(interface_file(rid).read_text())


def tolerance(rid: str, fragment: str) -> dict:
    for t in interface(rid).get("tolerances") or []:
        if fragment in t["figure"]:
            return {"figure": t["figure"], "tolerance": t["tolerance"], "basis": t.get("basis"),
                    "notes": t.get("notes"),
                    "source": f"{interface_file(rid).relative_to(REPO)} tolerances"}
    raise KeyError(f"{rid}: no tolerance '{fragment}'")


def param(rid: str, name: str):
    """A recorded parameter's value (interface file `parameters`)."""
    for p in interface(rid).get("parameters") or []:
        if p["name"] == name:
            return p["value"]
    raise KeyError(f"{rid}: no parameter {name}")


def bound_of(tol: dict, commanded: float) -> float:
    """The acceptance bound of a recorded tolerance for a commanded figure: the larger of
    its relative part (of |commanded|) and its absolute part."""
    t = tol["tolerance"]
    return max(abs(commanded) * t.get("relative", 0.0), t.get("absolute", 0.0))


def motion_row(rid: str, mid: str, joint: Optional[str] = None) -> dict:
    for m in interface(rid)["motions"]:
        if m["id"] == mid and (joint is None or m.get("joint") == joint):
            return m
    raise KeyError(f"{rid}: no motion {mid}")


#: The legs of a wheeled base's drive (workspace spec §3: forward, back, sideways, turn).
DRIVE_LEGS = ("forward", "back", "left", "right", "turn")


def required_motions(rid: str) -> List[str]:
    """The smoke-run motions a case must pass, from the robot's recorded motions (workspace
    spec §3, simulator spec Terms: drive or walk, arm, gripper, head and action group, as the
    robot has them): a drive is one motion per leg, a head one per recorded joint."""
    out = []
    for m in interface(rid).get("motions") or []:
        if m["id"] == "drive":
            out += [f"drive_{leg}" for leg in DRIVE_LEGS]
        elif m["id"] == "head":
            out.append(m["joint"])
        else:
            out.append(m["id"])
    return out


def console_profiles() -> List[str]:
    """The console's packaged profile ids (read from its tree; the console judges)."""
    out = []
    for p in sorted((CONSOLE / "src" / "robot_console" / "profiles").glob("*.yaml")):
        m = re.search(r"^id:\s*(\S+)", p.read_text(), re.M)
        if m:
            out.append(m.group(1))
    return out


# =========================================================================== processes


def port_free(port: int) -> bool:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_port_free(port: int, timeout: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if port_free(port):
            return True
        time.sleep(0.3)
    return False


class Proc:
    """A child process (own process group) logging to a file."""

    def __init__(self, args: List[str], log: Path):
        self.args, self.log = args, log
        self.logf = open(log, "w")
        self.proc = subprocess.Popen(args, cwd=REPO, stdout=self.logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def text(self) -> str:
        try:
            return self.log.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def wait_for(self, prefix: str, timeout: float) -> str:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            for line in self.text().splitlines():
                if line.startswith(prefix):
                    return line
            if self.proc.poll() is not None:
                raise RuntimeError(f"{Path(self.args[0]).name} exited {self.proc.returncode}: "
                                   f"{self.text()[-2500:]}")
            time.sleep(0.5)
        raise TimeoutError(f"no '{prefix}' within {timeout:.0f} s: {self.text()[-2500:]}")

    def stop(self, timeout: float = 90.0) -> Optional[int]:
        """SIGINT to the process itself (its documented stop), SIGKILL to the group last."""
        if self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(15)
        self.logf.close()
        return self.proc.returncode


def host_load() -> dict:
    l1, l5, l15 = os.getloadavg()
    return {"load1": round(l1, 2), "load5": round(l5, 2), "load15": round(l15, 2),
            "ncpu": os.cpu_count()}


def wait_low_load(max_load: float, max_wait: float, say) -> dict:
    t0 = time.monotonic()
    while True:
        ld = host_load()
        if ld["load1"] <= max_load:
            ld["waited_s"] = round(time.monotonic() - t0, 1)
            return ld
        if time.monotonic() - t0 > max_wait:
            ld["waited_s"] = round(time.monotonic() - t0, 1)
            ld["note"] = f"load still above {max_load} after {max_wait:.0f} s; ran anyway"
            say(f"  load {ld['load1']} > {max_load} after {max_wait:.0f} s; running anyway")
            return ld
        say(f"  host load {ld['load1']} > {max_load}; waiting")
        time.sleep(20)


def docker_left(sim_port: int) -> List[str]:
    try:
        out = subprocess.run(["docker", "ps", "-a", "--filter", f"label=rsim.sim_port={sim_port}",
                              "--format", "{{.Names}}"], stdout=subprocess.PIPE, text=True,
                             timeout=30).stdout
        return [x for x in out.split() if x]
    except Exception as exc:
        return [f"docker ps failed: {exc}"]


def parse_ready(line: str) -> List[dict]:
    """The wire of a readiness line: `... wire(s): <id> ws://h:p [ROS n distro]` (every
    robot is a single body with one wire)."""
    tail = line.split("wire(s):", 1)[-1]
    return [{"robot": m.group(1), "port": int(m.group(3)), "ros": m.group(4),
             "url": f"ws://{m.group(2)}:{m.group(3)}"}
            for m in re.finditer(r"(\w+) ws://([\d.]+):(\d+)\s*\[([^\]]+)\]", tail)]


# =========================================================================== rendering


def robot_bbox(rd: dict):
    pts = np.array([b["pos"] for b in rd["bodies"].values()])
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)), 0.25)


#: The vertical field of view of every evidence viewpoint, deg (passed with the view, so the
#: projection below matches the render whatever the scene model's default).
FOVY = 45.0


def free_view(lookat, distance: float, azimuth: float, elevation: float) -> dict:
    """The documented `{pos, target, fovy}` viewpoint (simulator/README.md, control port)
    of a camera `distance` from `lookat`, looking along azimuth/elevation (deg, MuJoCo's
    free-camera convention: forward = (cos el cos az, cos el sin az, sin el))."""
    az, el = math.radians(azimuth), math.radians(elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    target = np.asarray(lookat, float)
    return {"pos": [float(x) for x in target - distance * fwd],
            "target": [float(x) for x in target], "fovy": FOVY}


def project(view: dict, point, width: int, height: int):
    """Where a world point appears in a render of a `{pos, target, fovy}` view: (column,
    row, depth along the view axis), or None when it is behind the eye or out of frame.
    The camera has no roll (up is world z), as the simulation's free camera."""
    eye, target = np.asarray(view["pos"], float), np.asarray(view["target"], float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = np.asarray(point, float) - eye
    z = float(v @ fwd)
    if z <= 1e-6:
        return None
    f = (height / 2.0) / math.tan(math.radians(view.get("fovy", FOVY)) / 2.0)
    col = width / 2.0 + f * float(v @ right) / z
    row = height / 2.0 - f * float(v @ up) / z
    if not (0 <= col < width and 0 <= row < height):
        return None
    return col, row, z


def shown(depth: np.ndarray, view: dict, point, margin: float = OBJECT_DEPTH_MARGIN_M) -> bool:
    """Whether a world point is in the picture of `view` and not hidden: it projects into
    the frame and, around its pixel, the depth render reaches it (nothing more than
    `margin` m nearer, which allows for the object's own surface in front of its origin)."""
    h, w = depth.shape
    p = project(view, point, w, h)
    if p is None:
        return False
    c, r, z = int(p[0]), int(p[1]), p[2]
    win = depth[max(0, r - 1):r + 2, max(0, c - 1):c + 2]
    return bool((win >= z - margin).any())


def depth_render(sp: SimPort, view: dict, width: int, height: int) -> np.ndarray:
    r = sp.call("render", view=view, width=width, height=height, format="depth")
    return np.frombuffer(r["_payload"], np.float32).reshape(height, width)


def choose_view(sp: SimPort, rid: str, mobile: bool, objects: Optional[Dict[str, str]] = None) -> dict:
    """A view showing the whole robot with a clear line of sight and as much of its
    surroundings as possible -- and, for an arm, every one of its worktop `objects` (name
    -> body) in the picture: candidate eyes around the robot, each checked with a depth
    render (nothing nearer than the robot inside the robot's image window; each object
    projected into the frame and reached by the depth render)."""
    objects = objects or {}
    rd = sp.call("readings", robot=rid)
    opos = {}
    if objects:
        bodies = sp.call("bodies", names=list(objects.values()))["bodies"]
        opos = {n: bodies[b]["pos"] for n, b in objects.items() if b in bodies}
        rd = dict(rd, bodies=dict(rd["bodies"], **bodies))
    centre, size = robot_bbox(rd)
    yaw = math.degrees(yaw_of_wxyz(rd["base"]["quat"]))
    W, H = 160, 90
    dists = [max(1.3, 2.6 * size), max(1.0, 2.0 * size), max(0.8, 1.5 * size)]
    els = [-28.0] if mobile else [-25.0]
    best = None        # every object shown
    best_any = None    # the most objects shown (only used when no view shows them all)
    for dist in dists:
        for el in els:
            for daz in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                view = free_view(centre, dist, yaw + daz + 180.0, el)
                d = depth_render(sp, view, W, H)
                half = math.degrees(math.atan2(0.6 * size, dist))
                ph = int(min(H / 2 - 1, max(2, half / FOVY * H)))
                pw = int(min(W / 2 - 1, max(2, ph)))
                win = d[H // 2 - ph:H // 2 + ph, W // 2 - pw:W // 2 + pw]
                near = float((win < dist - 0.6 * size - 0.05).mean())
                if near > 0.03:
                    continue
                context = float(np.clip(d, 0, 8).mean())
                score = context - 0.4 * abs(daz) / 180.0
                seen = [n for n, p in opos.items() if shown(d, view, p)]
                cand = (score, view, near, context, seen)
                if len(seen) == len(objects):
                    if best is None or score > best[0]:
                        best = cand
                elif best_any is None or (len(seen), score) > (len(best_any[4]), best_any[0]):
                    best_any = cand
        if best is not None:
            break
    pick = best or best_any
    if pick is None:
        return {"frame_robot": rid, "elevation": -30.0}
    return dict(pick[1], _clear_fraction=round(1 - pick[2], 3), _context_m=round(pick[3], 2))


#: a cleared scene object is held 50 m under the scene (simulator spec §2.3)
CLEARED_BELOW_M = 40.0


def cleared_lists(sp: SimPort, row: dict) -> dict:
    """The scene objects cleared for the six objects an arm stands among, from the documented
    `scene` and `robots` answers (simulator/README.md): those the scene cleared for them at
    start (`staging.scene.cleared`) and those cleared for this arm (the rest of its `robots`
    row's `cleared`), and whether every one of them is held under the scene now (`bodies`)."""
    sc = sp.call("scene")
    at_start = list(((sc.get("staging") or {}).get("scene") or {}).get("cleared") or [])
    named = list(row.get("cleared") or [])
    names = at_start + [n for n in named if n not in at_start]
    bodies = sp.call("bodies", names=names)["bodies"] if names else {}
    floor = sc.get("floor_z") or 0.0
    return {"cleared_at_start": at_start,
            "cleared_for_arm": [n for n in named if n not in at_start],
            "cleared_named_by_robots": set(at_start) <= set(named),
            "cleared_held_under_scene": all(
                (bodies.get(n) or {}).get("pos", [0, 0, 0])[2] < floor - CLEARED_BELOW_M
                for n in names)}


def objects_in_picture(sp: SimPort, view: dict, objects: Dict[str, str]) -> Dict[str, bool]:
    """For each worktop object (name -> body), whether the scene picture of `view` shows
    it (checked on a 320x180 depth render of the same view)."""
    if "pos" not in view:          # the simulation's own framing: not projectable here
        return {n: False for n in objects}
    bodies = sp.call("bodies", names=list(objects.values()))["bodies"]
    d = depth_render(sp, {k: x for k, x in view.items() if not k.startswith("_")}, 320, 180)
    return {n: b in bodies and shown(d, view, bodies[b]["pos"]) for n, b in objects.items()}


def render(sp: SimPort, view: dict, path: Path, width=1280, height=720) -> dict:
    v = {k: x for k, x in view.items() if not k.startswith("_")}
    r = sp.call("render", view=v, width=width, height=height, format="png")
    path.write_bytes(r["_payload"])
    st = png_stats(r["_payload"])
    return {"file": path.name, "view": v, "sim_time": r.get("sim_time"), **st}


# =========================================================================== motions


def twist(x=0.0, y=0.0, z=0.0) -> dict:
    return {"linear": {"x": x, "y": y, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": z}}


class Ctx:
    """Everything a motion needs."""

    def __init__(self, rid, sp: SimPort, wire: dict, outdir: Path, view: dict, say):
        self.rid, self.sp, self.wire, self.out, self.view, self.say = rid, sp, wire, outdir, view, say

    def readings(self) -> dict:
        return self.sp.call("readings", robot=self.rid)

    def joints(self) -> Dict[str, float]:
        return {k: v["position"] for k, v in self.readings()["joints"].items()}

    def shot(self, name: str, when: str) -> str:
        p = self.out / f"motion_{name}_{when}.png"
        render(self.sp, self.view, p)
        return p.name


def run_motion(ctx: Ctx, name: str, fn) -> dict:
    """One motion with its before/after renders; an exception fails the motion."""
    rec = {"name": name}
    try:
        rec["renders"] = {"before": ctx.shot(name, "before")}
        rec.update(fn())
        time.sleep(0.3)
        rec["renders"]["after"] = ctx.shot(name, "after")
    except Exception as exc:
        rec["pass"] = False
        rec.setdefault("problems", []).append(f"error: {exc!r}")
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec.setdefault("pass", not rec.get("problems"))
    ctx.say(f"    motion {name}: {'PASS' if rec['pass'] else 'FAIL'}"
            + ("" if rec["pass"] else f" {rec.get('problems')}"))
    return rec


# --------------------------------------------------------------------------- wheeled base

#: (name, vx m/s, vy m/s, wz rad/s, s). Each leg's commanded displacement plus its acceptance
#: bound stays inside the travel a floor placement guarantees (simulator spec §2.3: forward
#: 0.5 m, back and each side 0.25 m): 0.25 m forward and back to the start, 0.20 m to each
#: side and back, then a turn in place.
DRIVES = [("forward", 0.2, 0.0, 0.0, 1.25), ("back", -0.2, 0.0, 0.0, 1.25),
          ("left", 0.0, 0.2, 0.0, 1.0), ("right", 0.0, -0.2, 0.0, 1.0),
          ("turn", 0.0, 0.0, 0.5, 2.0)]


def stamp_of(msg: dict) -> float:
    st = msg["header"]["stamp"]
    return st.get("secs", st.get("sec", 0)) + st.get("nsecs", st.get("nanosec", 0)) * 1e-9


def pose_at(history, t: float):
    """The odometry pose at wall time t, linearly interpolated between the two messages
    whose header stamps bracket it (position; orientation of the nearer one)."""
    rows = sorted(((stamp_of(m), m) for _, m in history), key=lambda r: r[0])
    before = [r for r in rows if r[0] <= t]
    after = [r for r in rows if r[0] > t]
    if not before:
        r = after[0]
        return r[1]["pose"]["pose"], r[0] - t
    if not after:
        r = before[-1]
        return r[1]["pose"]["pose"], r[0] - t
    (ta, ma), (tb, mb) = before[-1], after[0]
    f = (t - ta) / (tb - ta) if tb > ta else 0.0
    pa, pb = ma["pose"]["pose"], mb["pose"]["pose"]
    pos = {k: pa["position"][k] + f * (pb["position"][k] - pa["position"][k]) for k in ("x", "y", "z")}
    near = pa if f < 0.5 else pb
    return {"position": pos, "orientation": near["orientation"]}, (ta if f < 0.5 else tb) - t


def drive_motions(ctx: Ctx) -> List[dict]:
    """Forward, back, left, right and an in-place turn on the base wire, each a timed
    recorded /cmd_vel command followed by the recorded stop (zero Twist), confirmed by
    the recorded odometry. Travel: 0.25 m forward/back and 0.20 m to each side, each time
    back to the start (DRIVES)."""
    w, rid = ctx.wire, ctx.rid
    row = motion_row(rid, "drive")
    stop_msg = row["stop"]["message"]
    rb = Rosbridge(w["url"])
    out = []
    try:
        odom_topic = "/odom"
        odom = Latest(rb, odom_topic)
        odom.keep = True
        odom.wait(20)
        if rid == "myagv":
            lin_tol = tolerance(rid, "drive displacement")
            yaw_tol = tolerance(rid, "drive rotation")
            rest_tol = tolerance(rid, "residual chassis speed")
        else:
            lin_tol = tolerance(rid, "translation displacement")
            yaw_tol = tolerance(rid, "yaw change")
            rest_tol = tolerance(rid, "residual motion after the stop")
        rb.advertise(row["command"]["name"], row["command"]["type"])
        time.sleep(1.0)
        # the stop once first: the robot starts from rest under the recorded stop
        rb.publish(row["stop"]["name"], stop_msg)
        time.sleep(0.5)
        for name, vx, vy, wz, dur in DRIVES:
            def one(name=name, vx=vx, vy=vy, wz=wz, dur=dur):
                problems = []
                p0 = odom.next()["pose"]["pose"]
                s0 = ctx.readings()["base"]
                cmd = twist(vx, vy, wz)
                t0 = time.monotonic()
                rb.publish(row["command"]["name"], cmd)
                time.sleep(dur)
                rb.publish(row["stop"]["name"], stop_msg)
                t_stop_wall = time.time()
                t_run = time.monotonic() - t0
                time.sleep(0.5)
                m05 = odom.next()
                time.sleep(1.0)
                m15 = odom.next()
                p1 = m15["pose"]["pose"]
                s1 = ctx.readings()["base"]
                # the odometry's own pose at the instant of the stop command, by its
                # header stamps (the wire's ROS time is the host's wall clock)
                p_stop, stop_lag = pose_at(odom.history, t_stop_wall)
                odom.history.clear()
                th0 = yaw_of_quat_xyzw(p0["orientation"])

                def local(pa, pb):
                    dx = pb["position"]["x"] - pa["position"]["x"]
                    dy = pb["position"]["y"] - pa["position"]["y"]
                    return (dx * math.cos(th0) + dy * math.sin(th0),
                            -dx * math.sin(th0) + dy * math.cos(th0),
                            wrap(yaw_of_quat_xyzw(pb["orientation"]) - yaw_of_quat_xyzw(pa["orientation"])))

                fwd, lat, dth = local(p0, p1)
                want = (vx * t_run, vy * t_run, wz * t_run)
                rec = {"wire": w["url"], "command": {"topic": row["command"]["name"],
                                                     "type": row["command"]["type"],
                                                     "message": cmd, "duration_s": round(t_run, 3)},
                       "stop": {"topic": row["stop"]["name"], "message": stop_msg},
                       "feedback": odom_topic,
                       "commanded": {"forward_m": round(want[0], 4), "left_m": round(want[1], 4),
                                     "yaw_rad": round(want[2], 4)},
                       "measured": {"forward_m": round(fwd, 4), "left_m": round(lat, 4),
                                    "yaw_rad": round(dth, 4)}}
                sy0 = yaw_of_wxyz(s0["quat"])
                sdx, sdy = s1["pos"][0] - s0["pos"][0], s1["pos"][1] - s0["pos"][1]
                rec["sim_readings_crosscheck"] = {
                    "forward_m": round(sdx * math.cos(sy0) + sdy * math.sin(sy0), 4),
                    "left_m": round(-sdx * math.sin(sy0) + sdy * math.cos(sy0), 4),
                    "yaw_rad": round(wrap(yaw_of_wxyz(s1["quat"]) - sy0), 4)}
                if name == "turn":
                    b = bound_of(yaw_tol, want[2])
                    err = abs(dth - want[2])
                    rec["bound"] = {"figure": yaw_tol["figure"], "tolerance": yaw_tol["tolerance"],
                                    "bound": round(b, 4), "unit": "rad",
                                    "rule": "|measured yaw - commanded yaw| <= max(relative*|commanded|, absolute)"}
                    trans = math.hypot(fwd, lat)
                    rec["measured"]["translation_m"] = round(trans, 4)
                    lb = bound_of(lin_tol, 0.0)
                    if err > b:
                        problems.append(f"yaw {dth:.3f} rad vs commanded {want[2]:.3f} (bound {b:.3f})")
                    if lb and trans > lb:
                        problems.append(f"in-place turn translated {trans:.3f} m (> {lb:.3f})")
                else:
                    want_d = math.hypot(want[0], want[1])
                    err = math.hypot(fwd - want[0], lat - want[1])
                    b = bound_of(lin_tol, want_d)
                    rec["bound"] = {"figure": lin_tol["figure"], "tolerance": lin_tol["tolerance"],
                                    "bound": round(b, 4), "unit": "m",
                                    "rule": "|measured - commanded displacement vector| <= max(relative*|commanded|, absolute)"}
                    if err > b:
                        problems.append(f"displacement ({fwd:.3f}, {lat:.3f}) m vs commanded "
                                        f"({want[0]:.3f}, {want[1]:.3f}) (error {err:.3f} > {b:.3f})")
                rec["error"] = round(err, 4)
                # at rest after the stop. Rotation is compared at the wheel rim: a yaw
                # (rate) times the recorded (lx + ly) is the rim travel (speed) it causes.
                kin = row.get("kinematics") or {}
                lxly = kin.get("lx_plus_ly") or (kin.get("lx", 0.0) + kin.get("ly", 0.0))
                rest = {}
                if rid == "myagv":
                    tw = m05["twist"]["twist"]
                    speed = math.hypot(tw["linear"]["x"], tw["linear"]["y"])
                    rim = abs(tw["angular"]["z"]) * lxly
                    lim = rest_tol["tolerance"]["absolute"]
                    a05, a15 = m05["pose"]["pose"], p1
                    dpos = math.hypot(a15["position"]["x"] - a05["position"]["x"],
                                      a15["position"]["y"] - a05["position"]["y"])
                    dyaw = abs(wrap(yaw_of_quat_xyzw(a15["orientation"]) - yaw_of_quat_xyzw(a05["orientation"])))
                    rest = {"figure": rest_tol["figure"], "tolerance": rest_tol["tolerance"],
                            "lx_plus_ly_m": lxly,
                            "odom_twist_0_5s": {"linear_speed_mps": round(speed, 4),
                                                "angular_z_radps": tw["angular"]["z"],
                                                "angular_at_rim_mps": round(rim, 4)},
                            "odom_change_0_5_to_1_5s": {"translation_m": round(dpos, 4),
                                                        "yaw_rad": round(dyaw, 4),
                                                        "yaw_at_rim_m": round(dyaw * lxly, 4)},
                            "rule": f"/odom twist 0.5 s after the zero Twist: linear speed and |angular.z|*(lx+ly) "
                                    f"<= {lim} m/s; then /odom still for 1 s: translation and |yaw|*(lx+ly) <= {lim} m"}
                    if speed > lim + 1e-9 or rim > lim + 1e-9:
                        problems.append(f"not at rest 0.5 s after the stop: {speed:.3f} m/s, "
                                        f"{tw['angular']['z']:.3f} rad/s")
                    if dpos > lim + 1e-9 or dyaw * lxly > lim + 1e-9:
                        problems.append(f"odometry still moving after the stop: {dpos:.4f} m, {dyaw:.4f} rad")
                else:
                    lim = rest_tol["tolerance"]["absolute"]
                    resid = math.hypot(p1["position"]["x"] - p_stop["position"]["x"],
                                       p1["position"]["y"] - p_stop["position"]["y"])
                    ryaw = abs(wrap(yaw_of_quat_xyzw(p1["orientation"]) - yaw_of_quat_xyzw(p_stop["orientation"])))
                    rest = {"figure": rest_tol["figure"], "tolerance": rest_tol["tolerance"],
                            "lx_plus_ly_m": lxly,
                            "stop_pose_from": f"/odom interpolated at the stop's wall time by header stamp "
                                              f"(nearest stamp {stop_lag:+.3f} s)",
                            "travel_after_stop_m": round(resid, 4),
                            "yaw_after_stop_rad": round(ryaw, 4),
                            "yaw_after_stop_at_rim_m": round(ryaw * lxly, 4),
                            "rule": f"/odom from the zero Twist to 1.5 s after it: travel <= {lim} m and "
                                    f"|yaw|*(lx+ly) <= {lim} m"}
                    if resid > lim + 1e-9:
                        problems.append(f"travelled {resid:.3f} m after the stop (> {lim})")
                    if ryaw * lxly > lim + 1e-9:
                        problems.append(f"turned {ryaw:.3f} rad after the stop (rim {ryaw * lxly:.3f} m > {lim})")
                rec["rest"] = rest
                rec["problems"] = problems
                return rec
            out.append(run_motion(ctx, f"drive_{name}", one))
        rb.publish(row["stop"]["name"], stop_msg)
    finally:
        rb.close()
    return out


# --------------------------------------------------------------------------- joints helpers


def wait_settled(get, names, target: Dict[str, float], tol_of, timeout: float,
                 still: float, window: float = STILL_WINDOW_S) -> dict:
    """Poll `get()` (name -> position) until every named joint is within its tolerance of
    the target and moved less than `still` over `window`; returns the last samples."""
    t0 = time.monotonic()
    prev = get()
    last = prev
    reached_at = None
    while True:
        time.sleep(window)
        cur = get()
        err = {k: abs(cur[k] - v) for k, v in target.items()}
        moved = {k: abs(cur[k] - prev[k]) for k in names}
        ok = all(err[k] <= tol_of(k) for k in target) and all(m < still for m in moved.values())
        if ok and reached_at is None:
            reached_at = time.monotonic() - t0
        last = {"positions": cur, "error": err, "moved_last_window": moved,
                "settled": ok, "t_s": round(time.monotonic() - t0, 2)}
        if ok or time.monotonic() - t0 > timeout:
            return last
        prev = cur


def rounded(d: dict, n=4) -> dict:
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


# --------------------------------------------------------------------------- reBot Arm B601-RS


def rebot_finger_m_per_motor_rad(grip: dict) -> Dict[str, float]:
    """Metres of each finger joint on /rebotarm/joint_states per gripper motor rad, as the
    reBot record states it (motions[gripper].command.fields[command.position].notes). A record
    that stops saying so fails the gripper motion, naming the change."""
    note = next(f for f in grip["command"]["fields"] if f["field"] == "command.position").get("notes", "")
    m = re.search(r"(gripper_joint1)\s*=\s*([\d.]+) m and (gripper_joint2)\s*=\s*([\d.]+) m per motor rad",
                  " ".join(str(note).split()))
    if not m:
        raise ValueError("robots_specs/rebot_b601_rs/ros2.yml no longer states the finger metres per gripper "
                         f"motor rad (command.position notes {note!r}); update the gripper judgement")
    return {m.group(1): float(m.group(2)), m.group(3): float(m.group(4))}


def action_problems(res: dict, what: str) -> List[str]:
    """A rosbridge `action_result` that is not a succeeded goal (GoalStatus SUCCEEDED = 4,
    where rosbridge reports the status)."""
    out = []
    if not res.get("result", False):
        out.append(f"{what}: action failed: {res.get('values')}")
    elif res.get("status") is not None and res["status"] != 4:
        out.append(f"{what}: goal status {res['status']} (not SUCCEEDED)")
    return out


def rebot_b601_rs_motions(ctx: Ctx) -> List[dict]:
    """The recorded arm and gripper actions on the vendor wire: the FollowJointTrajectory
    example (joint1..joint6) and the GripperCommand example (gripper motor rad), judged by
    the recorded feedback -- /rebotarm/joint_states for the arm joints and the fingers,
    /rebotarm/gripper/state for the gripper motor, the action results and
    /rebotarm/arm_status -- against the recorded tolerances."""
    rid = "rebot_b601_rs"
    w = ctx.wire
    arm = motion_row(rid, "arm")
    grip = motion_row(rid, "gripper")
    t_arm = tolerance(rid, "arm joint final position")
    t_grip = tolerance(rid, "gripper motor final position")
    goal_arm = arm["command"]["example"]
    names = list(goal_arm["trajectory"]["joint_names"])
    target = dict(zip(names, (float(x) for x in goal_arm["trajectory"]["points"][-1]["positions"])))

    def feedback_topic(row: dict, suffix: str) -> str:
        return next(f["name"] for f in row["feedback"] if f["name"].endswith(suffix))

    js_topic = feedback_topic(arm, "/joint_states")
    status_topic = feedback_topic(arm, "/arm_status")
    gs_topic = feedback_topic(grip, "/gripper/state")
    rb = Rosbridge(w["url"])
    out = []
    try:
        js = Latest(rb, js_topic)
        gs = Latest(rb, gs_topic)
        states: List[tuple] = []
        rb.subscribe(status_topic, lambda m: states.append((time.monotonic(), m.get("state_machine"))))
        js.wait(20)
        gs.wait(20)

        def fb() -> Dict[str, float]:
            m = js.next()
            return dict(zip(m["name"], m["position"]))

        def fbv() -> Dict[str, float]:
            m = js.msg
            return dict(zip(m["name"], m.get("velocity") or [0.0] * len(m["name"])))

        def do_arm():
            lim = t_arm["tolerance"]["absolute"]
            before = fb()
            t0 = time.monotonic()
            res = rb.action(arm["command"]["name"], arm["command"]["type"], goal_arm, timeout=60)
            t_result = round(time.monotonic() - t0, 2)
            st = wait_settled(fb, names, target, lambda k: lim, SETTLE_S, still=STILL_RAD)
            vel = fbv()
            time.sleep(0.3)
            seen = [s for t, s in states if t >= t0]
            last = states[-1][1] if states else None
            values = res.get("values") or {}
            problems = action_problems(res, "arm")
            if isinstance(values, dict) and values.get("error_code", 0) != 0:
                problems.append(f"error_code {values.get('error_code')} {values.get('error_string')!r} "
                                "(not SUCCESSFUL)")
            for k in names:
                if st["error"][k] > lim:
                    problems.append(f"{k}: {st['positions'][k]:.4f} vs {target[k]} (> {lim})")
            vmax = max(abs(vel.get(k, 0.0)) for k in names)
            if vmax >= REST_SPEED_RADPS:
                problems.append(f"not at rest: |velocity| {vmax:.4f} rad/s")
            if not st["settled"]:
                problems.append("did not settle at the goal")
            if "TRAJ_RUNNING" not in seen or last != "IDLE":
                problems.append(f"{status_topic} state_machine {seen} (last {last}): not TRAJ_RUNNING, then IDLE")
            sim = ctx.joints()
            return {"wire": w["url"], "command": {"action": arm["command"]["name"],
                                                  "type": arm["command"]["type"], "goal": goal_arm},
                    "feedback": f"action result + {js_topic} position[0..5] (measured) + {status_topic}",
                    "commanded": target,
                    "before": rounded({k: before[k] for k in names}),
                    "action_result": values, "action_status": res.get("status"),
                    "result_after_s": t_result,
                    "arm_status": {"state_machine_seen": seen, "last": last},
                    "measured": rounded({k: st["positions"][k] for k in names}),
                    "error": rounded(st["error"]),
                    "velocity_after": rounded({k: vel.get(k) for k in names}),
                    "sim_readings_crosscheck": rounded({k: sim[k] for k in names if k in sim}),
                    "bound": {"figure": t_arm["figure"], "tolerance": t_arm["tolerance"],
                              "rule": "the goal succeeds (error_code SUCCESSFUL); every joint within the "
                                      "absolute tolerance of the last point; at rest = |velocity| < "
                                      f"{REST_SPEED_RADPS} rad/s and still (< {STILL_RAD} rad over "
                                      f"{STILL_WINDOW_S} s; harness heuristics); arm_status TRAJ_RUNNING, "
                                      "then IDLE"},
                    "settle_time_s": st["t_s"], "problems": problems}

        def motor() -> Dict[str, float]:
            return {"gripper": float(gs.next()["position"])}

        def do_grip():
            lim = t_grip["tolerance"]["absolute"]
            per_rad = rebot_finger_m_per_motor_rad(grip)
            pos_field = next(f for f in grip["command"]["fields"] if f["field"] == "command.position")
            goal = grip["command"]["example"]
            before = motor()["gripper"]
            want = float(goal["command"]["position"])
            if abs(before - want) <= 2 * lim:   # already there: to the other end, so the jaw moves
                want = float(pos_field["min"]) if want > (pos_field["min"] + pos_field["max"]) / 2 \
                    else float(pos_field["max"])
                goal = {"command": dict(goal["command"], position=want)}
            res = rb.action(grip["command"]["name"], grip["command"]["type"], goal, timeout=30)
            st = wait_settled(motor, ["gripper"], {"gripper": want}, lambda k: lim, SETTLE_S, still=STILL_RAD)
            vel = float(gs.msg.get("velocity") or 0.0)
            fingers = {k: v for k, v in fb().items() if k in per_rad}
            values = res.get("values") or {}
            problems = action_problems(res, "gripper")
            if isinstance(values, dict) and values.get("reached_goal") is False:
                problems.append(f"result.reached_goal false (result.position {values.get('position')})")
            if st["error"]["gripper"] > lim:
                problems.append(f"gripper motor {st['positions']['gripper']:.4f} rad vs {want} (> {lim})")
            if abs(vel) >= REST_SPEED_RADPS:
                problems.append(f"gripper not at rest ({vel:.4f} rad/s)")
            if not st["settled"]:
                problems.append("gripper did not settle")
            finger_want = {k: per_rad[k] * want for k in per_rad}
            finger_err = {k: abs(fingers[k] - finger_want[k]) if k in fingers else None for k in per_rad}
            for k, e in finger_err.items():
                if e is None:
                    problems.append(f"{js_topic} has no {k}")
                elif e > per_rad[k] * lim + 1e-6:
                    problems.append(f"{k}: {fingers[k]:.4f} m vs {finger_want[k]:.4f} (> {per_rad[k] * lim:.4f})")
            rd = ctx.readings()
            sim = {k: rd["joints"][k]["position"] for k in per_rad if k in rd["joints"]}
            if "gripper" in (rd.get("ctrl") or {}):
                sim["gripper_actuator_target_rad"] = rd["ctrl"]["gripper"]
            return {"wire": w["url"], "command": {"action": grip["command"]["name"],
                                                  "type": grip["command"]["type"], "goal": goal},
                    "feedback": f"action result + {gs_topic} position (motor rad) + "
                                f"{js_topic} position[6..7] (fingers, m)",
                    "commanded": {"gripper": want}, "before": {"gripper": round(before, 4)},
                    "action_result": values, "action_status": res.get("status"),
                    "measured": {"gripper": round(st["positions"]["gripper"], 4)},
                    "error": round(st["error"]["gripper"], 4),
                    "velocity_after": vel,
                    "fingers": {"commanded_m": rounded(finger_want, 5), "measured_m": rounded(fingers, 5),
                                "m_per_motor_rad": per_rad},
                    "sim_readings_crosscheck": rounded(sim),
                    "bound": {"figure": t_grip["figure"], "tolerance": t_grip["tolerance"],
                              "rule": "the goal succeeds with result.reached_goal; the gripper motor within the "
                                      "absolute tolerance of the goal and each finger within the tolerance times "
                                      f"its m per motor rad; at rest = |velocity| < {REST_SPEED_RADPS} rad/s "
                                      f"and still (< {STILL_RAD} rad over {STILL_WINDOW_S} s; harness "
                                      "heuristics)"},
                    "settle_time_s": st["t_s"], "problems": problems}

        out.append(run_motion(ctx, "arm", do_arm))
        out.append(run_motion(ctx, "gripper", do_grip))
    finally:
        rb.close()
    return out


# --------------------------------------------------------------------------- ROSMASTER X3 PLUS


def rosmaster_arm_motions(ctx: Ctx) -> List[dict]:
    """/TargetAngle (yahboomcar_msgs/ArmJoint): the arm (all six servos, gripper held)
    and the gripper (single-servo form, the recorded example); judged by the measured
    servo angles of the /CurrentAngle service."""
    w = ctx.wire
    arm = motion_row("rosmaster_x3_plus", "arm")
    grip = motion_row("rosmaster_x3_plus", "gripper")
    t_arm = tolerance("rosmaster_x3_plus", "arm joint")
    t_grip = tolerance("rosmaster_x3_plus", "gripper reached")
    rb = Rosbridge(w["url"])
    out = []
    names = ["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint4", "arm_joint5", "grip_joint"]

    def measured() -> List[float]:
        r = rb.call("/CurrentAngle", {}, timeout=10)
        return [float(a) for a in r.get("angles", [])]

    def to_joint(i: int, deg: float) -> float:
        # recorded mappings: arm joint = servo deg - 90; gripper 30..180 deg -> -pi/2..0
        if i < 5:
            return math.radians(deg - 90.0)
        return (deg - 180.0) / 150.0 * (math.pi / 2)

    try:
        rb.advertise(arm["command"]["name"], arm["command"]["type"])
        time.sleep(1.0)

        def settle(want_deg: Dict[int, float], timeout: float):
            t0 = time.monotonic()
            prev = measured()
            while True:
                time.sleep(0.5)
                cur = measured()
                errs = {i: abs(to_joint(i, cur[i]) - to_joint(i, d)) for i, d in want_deg.items()}
                lims = {i: (t_grip if i == 5 else t_arm)["tolerance"]["absolute"] for i in want_deg}
                still = all(abs(cur[i] - prev[i]) < SERVO_STILL_DEG for i in range(6))
                ok = all(errs[i] <= lims[i] for i in want_deg) and still
                if ok or time.monotonic() - t0 > timeout:
                    return cur, errs, lims, ok, round(time.monotonic() - t0, 2)
                prev = cur

        def do_arm():
            before = measured()
            ex = arm["command"]["example"]
            joints = list(ex["joints"][:5]) + [int(round(before[5]))]
            msg = {"id": 0, "run_time": ex["run_time"], "angle": 0.0, "joints": joints}
            rb.publish(arm["command"]["name"], msg)
            cur, errs, lims, ok, t = settle({i: joints[i] for i in range(5)}, SETTLE_S)
            problems = [f"{names[i]}: servo {cur[i]:.1f} deg vs {joints[i]} (error {errs[i]:.4f} rad > {lims[i]})"
                        for i in range(5) if errs[i] > lims[i]]
            if not ok:
                problems.append("did not settle at the goal")
            sim = ctx.joints()
            return {"wire": w["url"], "command": {"topic": arm["command"]["name"],
                                                  "type": arm["command"]["type"], "message": msg},
                    "feedback": "/CurrentAngle (measured servo angles, deg)",
                    "commanded_servo_deg": joints[:5],
                    "commanded": {names[i]: round(to_joint(i, joints[i]), 4) for i in range(5)},
                    "before_servo_deg": before,
                    "measured_servo_deg": cur[:5],
                    "measured": {names[i]: round(to_joint(i, cur[i]), 4) for i in range(5)},
                    "error": {names[i]: round(errs[i], 4) for i in range(5)},
                    "sim_readings_crosscheck": {n: round(sim[n], 4) for n in names[:5]},
                    "bound": {"figure": t_arm["figure"], "tolerance": t_arm["tolerance"],
                              "rule": "each arm joint (servo deg - 90) within the absolute tolerance; "
                                      f"at rest = measured angles change < {SERVO_STILL_DEG} deg over 0.5 s "
                                      "(harness heuristic)"},
                    "settle_time_s": t, "problems": problems}

        def do_grip():
            before = measured()
            ex = dict(grip["command"]["example"])
            if abs(before[5] - ex["angle"]) < 20:   # already there: open instead
                ex["angle"] = 30.0
            msg = {"id": ex["id"], "run_time": ex["run_time"], "angle": float(ex["angle"]), "joints": []}
            rb.publish(grip["command"]["name"], msg)
            cur, errs, lims, ok, t = settle({5: msg["angle"]}, SETTLE_S)
            problems = []
            if errs[5] > lims[5]:
                problems.append(f"grip servo {cur[5]:.1f} deg vs {msg['angle']} (error {errs[5]:.4f} rad > {lims[5]})")
            if not ok:
                problems.append("gripper did not settle")
            return {"wire": w["url"], "command": {"topic": grip["command"]["name"],
                                                  "type": grip["command"]["type"], "message": msg},
                    "feedback": "/CurrentAngle angles[5] (measured, deg)",
                    "commanded_servo_deg": msg["angle"],
                    "commanded": {"grip_joint": round(to_joint(5, msg["angle"]), 4)},
                    "before_servo_deg": before[5], "measured_servo_deg": cur[5],
                    "measured": {"grip_joint": round(to_joint(5, cur[5]), 4)},
                    "error": round(errs[5], 4),
                    "sim_readings_crosscheck": {"grip_joint": round(ctx.joints()["grip_joint"], 4)},
                    "bound": {"figure": t_grip["figure"], "tolerance": t_grip["tolerance"],
                              "rule": "grip_joint ((deg-180)/150*pi/2) within the absolute tolerance; at rest = "
                                      f"measured angles change < {SERVO_STILL_DEG} deg over 0.5 s (harness heuristic)"},
                    "settle_time_s": t, "problems": problems}

        out.append(run_motion(ctx, "arm", do_arm))
        out.append(run_motion(ctx, "gripper", do_grip))
    finally:
        rb.close()
    return out


# --------------------------------------------------------------------------- AiNex

#: How long the AiNex walks before the recorded stop, s. With the recorded example's
#: advance per gait period (plus the step cycle the stop completes) and the walk's
#: acceptance bound, the walk stays inside the forward travel a floor placement guarantees
#: (simulator spec §2.3: 0.5 m; tests/test_evidence_script.py checks it).
AINEX_WALK_S = 4.0


def ainex_walk_period(walk: dict, prm: dict) -> Tuple[float, float]:
    """(the nominal commanded advance per completed gait period, m; a gait period's wall time,
    s) for the walk parameters `prm`, as the AiNex record defines them
    (motions[walk].command.step_definition): the gait engine moves each foot
    advance_per_period.x_move_amplitude times x_move_amplitude per period, and a period is
    period_time / trajectory_step_s servo frames of servo_control_cycle (gait.defaults). A
    record that stops saying so fails the walk, naming the change."""
    cmd = walk["command"]
    factor = (cmd.get("advance_per_period") or {}).get("x_move_amplitude")
    gait = (walk.get("gait") or {}).get("defaults") or {}
    if not cmd.get("step_definition") or not factor or not gait.get("trajectory_step_s") \
            or not gait.get("servo_control_cycle"):
        raise ValueError("robots_specs/ainex/ros.yml no longer gives the walk's advance per gait "
                         "period (command.advance_per_period) or its servo frame timing "
                         "(gait.defaults); update the walk judgement")
    period = float(prm["period_time"]) / 1000.0 / gait["trajectory_step_s"] * gait["servo_control_cycle"]
    return float(factor) * float(prm["x_move_amplitude"]), period


def ainex_init_pose() -> Dict[str, float]:
    """The recorded init pose, rad by joint: the `/ainex_controller/init_pose` parameter of
    robots_specs/ainex/ros.yml, to which an action group returns the robot
    (motions[action_group].end_state) and from which its frames' offsets are counted."""
    return {k: float(v) for k, v in param("ainex", "/ainex_controller/init_pose").items()}


def ainex_joint_directions() -> Dict[str, int]:
    """The direction of every AiNex joint, as its record states it (robots_specs/ainex/ros.yml
    model.joint_directions): URDF joint angle = direction x the controller's angle. The init
    pose, the action-group frames and the head commands are the controller's angles; the control
    port reads the URDF joints. A record that stops giving every joint of the init pose one
    direction of +-1 fails the motions that need it, naming the change."""
    rows = (interface("ainex").get("model") or {}).get("joint_directions") or []
    out: Dict[str, int] = {}
    for r in rows:
        d = r.get("direction")
        if d not in (1, -1):
            raise ValueError(f"robots_specs/ainex/ros.yml model.joint_directions gives {r.get('joints')} the "
                             f"direction {d!r}, not +-1; update the AiNex judgement")
        for j in r.get("joints") or []:
            if j in out:
                raise ValueError(f"robots_specs/ainex/ros.yml model.joint_directions names {j} twice")
            out[j] = int(d)
    missing = [j for j in ainex_init_pose() if j not in out]
    if missing:
        raise ValueError("robots_specs/ainex/ros.yml model.joint_directions gives no direction for "
                         f"{missing}; update the AiNex judgement")
    return out


def ainex_controller_angles(readings: Dict[str, float], directions: Dict[str, int]) -> Dict[str, float]:
    """Control-port joint readings (URDF angles) as the controller's angles: direction x reading
    (a direction of +-1 is its own inverse). Joints without a recorded direction are left out."""
    return {j: directions[j] * float(v) for j, v in readings.items() if j in directions}


def ainex_group_frames(cmd: dict, name: str) -> List[tuple]:
    """The frames `[(time ms, {joint: offset rad})]` of the record's estimated action group
    `name` (robots_specs/ainex/<motions[action_group].command.estimated_groups>; offsets
    from the recorded init pose, a joint a frame does not name at its init angle)."""
    if not cmd.get("estimated_groups"):
        raise ValueError("robots_specs/ainex/ros.yml motions[action_group] names no estimated_groups "
                         "file; update the action-group judgement")
    doc = yaml.safe_load((SPECS / "ainex" / cmd["estimated_groups"]).read_text())
    group = (doc.get("groups") or {}).get(name)
    if group is None:
        raise ValueError(f"robots_specs/ainex/{cmd['estimated_groups']} has no group {name!r}")
    return [(int(f["time_ms"]), {k: float(v) for k, v in (f.get("offsets_rad") or {}).items()})
            for f in group["frames"]]


def ainex_frame_targets(frames: List[tuple], init: Dict[str, float]) -> List[Dict[str, float]]:
    """Each frame's target of every joint the frames name: init + the frame's offset (the
    init angle where the frame does not name the joint)."""
    named = sorted({j for _, off in frames for j in off})
    unknown = [j for j in named if j not in init]
    if unknown:
        raise ValueError(f"action-group frames name joints the recorded init pose lacks: {unknown}")
    return [{j: init[j] + off.get(j, 0.0) for j in named} for _, off in frames]


def ainex_held_targets(frames: List[tuple], init: Dict[str, float]) -> Dict[str, List[float]]:
    """The frame targets a group holds away from the init pose, by joint: a joint's target in
    a frame that equals its target in the previous frame and is not its init angle (a
    non-zero offset). The player sends a frame, then waits its time, so a joint stands on such
    a target for at least a whole frame; a target only passed through within one frame (the
    wave's elbow) is not held."""
    out: Dict[str, List[float]] = {}
    targets = ainex_frame_targets(frames, init)
    for (_, off), prev, cur in zip(frames[1:], targets, targets[1:]):
        for j, t in cur.items():
            if abs(t - prev[j]) < 1e-9 and abs(off.get(j, 0.0)) > 1e-9 \
                    and all(abs(t - x) > 1e-9 for x in out.get(j, [])):
                out.setdefault(j, []).append(t)
    return out


def ainex_standing_height(tol: dict) -> tuple:
    """(body name, standing height of its origin above the floor at the init pose, m), as the
    AiNex record states them (tolerances: the figure 'standing height of <body> origin at the
    init pose' and its notes 'Model value <h> m'). A record that stops saying so fails the
    action group, naming the change."""
    body = re.search(r"standing height of (\S+) origin at the init pose", tol["figure"])
    value = re.search(r"Model value ([\d.]+) m", " ".join(str(tol.get("notes") or "").split()))
    if not body or not value:
        raise ValueError("robots_specs/ainex/ros.yml no longer states the standing height at the init "
                         f"pose (figure {tol['figure']!r}, notes {tol.get('notes')!r}); update the "
                         "action-group judgement")
    return body.group(1), float(value.group(1))


def ainex_play_and_judge(sample, frames: List[tuple], init: Dict[str, float], lim: float) -> dict:
    """Judge an action group while it plays from control-port joint readings (`sample()`:
    joint -> position in the controller's angles, as the frames and the init pose are; the
    interface records no feedback for it): read every AG_SAMPLE_S s
    until every held frame target (ainex_held_targets) has been reached and every joint of
    the recorded init pose has been still for AG_QUIET_S s after the frames' time, or until
    the frames' time plus AG_MARGIN_S. Passes when each held target was reached within the
    recorded tolerance `lim` and the joints end at rest within `lim` of the init pose."""
    held = ainex_held_targets(frames, init)
    if not held:
        raise ValueError("the action group holds no frame target away from the init pose, so its "
                         "frames cannot show that it played; update the action-group judgement")
    targets = ainex_frame_targets(frames, init)
    play_s = sum(t for t, _ in frames) / 1000.0
    j0 = sample()
    judged = [j for j in init if j in j0]
    problems = [f"no reading of {j} (a joint of the recorded init pose)" for j in init if j not in j0]
    # the closest approach to every frame target away from the init angle (held ones judged)
    closest = {(j, t): abs(j0[j] - t) for tg in targets for j, t in tg.items()
               if abs(t - init[j]) > 1e-9 and j in j0}
    t0 = time.monotonic()
    prev, cur = j0, j0
    quiet_since = None
    rested = False
    while time.monotonic() - t0 < play_s + AG_MARGIN_S:
        time.sleep(AG_SAMPLE_S)
        cur = sample()
        for (j, t) in closest:
            closest[(j, t)] = min(closest[(j, t)], abs(cur[j] - t))
        reached = all(closest.get((j, t), math.inf) <= lim for j, ts in held.items() for t in ts)
        moving = any(abs(cur[j] - prev[j]) > AG_STILL_RAD for j in judged)
        prev = cur
        if reached and not moving and time.monotonic() - t0 >= play_s:
            quiet_since = quiet_since or time.monotonic()
            if time.monotonic() - quiet_since >= AG_QUIET_S:
                rested = True
                break
        else:
            quiet_since = None
    for j, ts in held.items():
        for t in ts:
            c = closest.get((j, t), math.inf)
            if c > lim:
                problems.append(f"{j} never came within {lim} rad of the frame target {t:.4f} the group "
                                f"holds (closest {c:.4f})")
    if not rested:
        problems.append(f"the joints did not come to rest within the frames' {play_s:g} s + {AG_MARGIN_S:g} s")
    final_err = {j: abs(cur[j] - init[j]) for j in judged}
    bad = {j: round(e, 4) for j, e in final_err.items() if e > lim}
    if bad:
        problems.append(f"not at the recorded init pose: {bad} (> {lim})")
    return {"held_targets": {j: [round(t, 4) for t in ts] for j, ts in held.items()},
            "held_targets_closest_rad": {f"{j} {t:.4f}": round(closest.get((j, t), math.inf), 4)
                                         for j, ts in held.items() for t in ts},
            "frame_targets_closest_rad": {f"{j} {t:.4f}": round(c, 4) for (j, t), c in closest.items()},
            "before": rounded({j: j0[j] for j in judged}),
            "measured": rounded({j: cur[j] for j in judged}),
            "final_error_vs_init_pose_rad": rounded(final_err),
            "frames_s": play_s, "duration_s": round(time.monotonic() - t0, 2), "at_rest": rested,
            "problems": problems}


def ainex_motions(ctx: Ctx) -> List[dict]:
    w = ctx.wire
    rb = Rosbridge(w["url"])
    out = []
    t_head = tolerance("ainex", "head joint")
    t_walk = tolerance("ainex", "walk displacement")
    t_drift = tolerance("ainex", "heading drift")
    t_ag = tolerance("ainex", "action group")
    t_stand = tolerance("ainex", "standing height")

    def servo_positions(ids) -> Dict[int, int]:
        r = rb.call("/ros_robot_controller/bus_servo/get_position", {"id": list(ids)}, timeout=10)
        res = {}
        for p in r.get("position", []):
            res[int(p["id"])] = int(p["position"])
        return res

    def pulse_to_rad(p: float) -> float:
        # recorded mapping: pulse = 500 + position_deg * 1000 / 240
        return math.radians((p - 500.0) * 240.0 / 1000.0)

    try:
        # ---------------- head pan / tilt
        for joint, servo in (("head_pan", 23), ("head_tilt", 24)):
            row = motion_row("ainex", "head", joint)

            def do_head(row=row, joint=joint, servo=servo):
                ex = row["command"]["example"]
                rb.advertise(row["command"]["name"], row["command"]["type"])
                time.sleep(0.8)
                before = servo_positions([servo])[servo]
                rb.publish(row["command"]["name"], {"position": ex["position"], "duration": ex["duration"]})
                lim = t_head["tolerance"]["absolute"]
                t0 = time.monotonic()
                prev = before
                ok = False
                while time.monotonic() - t0 < ex["duration"] + HEAD_SETTLE_MARGIN_S:
                    time.sleep(0.25)
                    cur = servo_positions([servo])[servo]
                    err = abs(pulse_to_rad(cur) - ex["position"])
                    if err <= lim and abs(cur - prev) <= HEAD_STILL_PULSES and time.monotonic() - t0 >= ex["duration"]:
                        ok = True
                        break
                    prev = cur
                # the sim-port reading (URDF angle) as the controller's angle, as commanded
                sim = ainex_controller_angles(ctx.joints(), ainex_joint_directions())[joint]
                problems = []
                if err > lim:
                    problems.append(f"{joint}: {pulse_to_rad(cur):.4f} rad vs {ex['position']} (> {lim})")
                if not ok:
                    problems.append(f"{joint}: did not settle")
                return {"wire": w["url"], "command": {"topic": row["command"]["name"],
                                                      "type": row["command"]["type"],
                                                      "message": {"position": ex["position"], "duration": ex["duration"]}},
                        "feedback": f"/ros_robot_controller/bus_servo/get_position servo {servo} (pulses)",
                        "commanded": {joint: ex["position"]},
                        "before_pulse": before, "measured_pulse": cur,
                        "measured": {joint: round(pulse_to_rad(cur), 4)}, "error": round(err, 4),
                        "sim_readings_crosscheck": {joint: round(sim, 4),
                                                    "note": "sim-port URDF reading x model.joint_directions "
                                                            "(the controller's angle); not judged"},
                        "bound": {"figure": t_head["figure"], "tolerance": t_head["tolerance"],
                                  "rule": "servo position (pulse-500)*0.24 deg within the absolute tolerance "
                                          f"after the move time, then still (<= {HEAD_STILL_PULSES} pulse over "
                                          "0.25 s; harness heuristic)"},
                        "problems": problems}
            out.append(run_motion(ctx, joint, do_head))
        # back to the centre (not judged: restores the initial head pose)
        for joint in ("head_pan", "head_tilt"):
            row = motion_row("ainex", "head", joint)
            rb.publish(row["command"]["name"], {"position": 0.0, "duration": 0.5})
        time.sleep(1.5)

        # ---------------- walk + recorded stop (AINEX_WALK_S, then the stop)
        walk = motion_row("ainex", "walk")

        def do_walk():
            ex = walk["command"]["example"]
            states = []
            rb.subscribe("/walking/is_walking", lambda m: states.append((time.monotonic(), bool(m["data"]))))
            prm = rb.call("/walking/get_param", {})["parameters"]
            prm = dict(prm)
            amp = ex["set_param"]["x_move_amplitude"]
            prm["x_move_amplitude"] = amp
            rb.advertise(walk["command"]["name"], walk["command"]["type"])
            time.sleep(0.8)
            r0 = ctx.readings()["base"]
            rb.publish(walk["command"]["name"], prm)
            time.sleep(0.4)
            t_start = time.monotonic()
            rb.call(ex["start"]["service"], ex["start"]["request"])
            time.sleep(AINEX_WALK_S)
            t_stop_call = time.monotonic()
            rb.call(walk["stop"]["name"], walk["stop"]["message"], timeout=30)
            t_stop_ret = time.monotonic()
            r_stop = ctx.readings()["base"]
            time.sleep(1.0)
            r1 = ctx.readings()["base"]
            time.sleep(1.0)
            r2 = ctx.readings()["base"]
            rb.unsubscribe("/walking/is_walking")
            yaw0 = yaw_of_wxyz(r0["quat"])
            dx, dy = r1["pos"][0] - r0["pos"][0], r1["pos"][1] - r0["pos"][1]
            fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
            lat = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
            drift = wrap(yaw_of_wxyz(r1["quat"]) - yaw0)
            # walking time: from the first True to the last False on /walking/is_walking
            t_true = next((t for t, s in states if s), None)
            t_false = next((t for t, s in reversed(states) if not s), None)
            walked = (t_false - t_true) if (t_true and t_false and t_false > t_true) else (t_stop_ret - t_start)
            # the nominal commanded displacement: the record's advance per gait period over
            # the gait periods completed (ainex_walk_period)
            per_period, period = ainex_walk_period(walk, prm)
            completed = int(round(walked / period))
            commanded = per_period * completed
            b = bound_of(t_walk, commanded)
            settle = math.hypot(r2["pos"][0] - r1["pos"][0], r2["pos"][1] - r1["pos"][1])
            problems = []
            if completed < 1:
                problems.append(f"no gait period completed (walked {walked:.3f} s)")
            if not (fwd > 0):
                problems.append(f"walked {fwd:.3f} m: wrong sign")
            if abs(fwd - commanded) > b:
                problems.append(f"forward {fwd:.3f} m vs commanded {commanded:.3f} m (bound {b:.3f})")
            if abs(drift) > t_drift["tolerance"]["absolute"]:
                problems.append(f"heading drift {drift:.3f} rad (> {t_drift['tolerance']['absolute']})")
            if abs(r1["pos"][2] - r0["pos"][2]) > WALK_FALL_M:
                problems.append(f"body height changed {r1['pos'][2] - r0['pos'][2]:.3f} m (fell?)")
            if not states or states[-1][1]:
                problems.append(f"/walking/is_walking did not end False: {[s for _, s in states]}")
            if settle > WALK_STILL_M:
                problems.append(f"body still moving after the stop: {settle:.4f} m in 1 s")
            return {"wire": w["url"],
                    "command": {"sequence": "get_param -> publish /walking/set_param -> /walking/command start",
                                "topic": walk["command"]["name"], "type": walk["command"]["type"],
                                "set_param": prm, "start": ex["start"], "walk_s": AINEX_WALK_S},
                    "stop": {"service": walk["stop"]["name"], "request": walk["stop"]["message"],
                             "returned_after_s": round(t_stop_ret - t_stop_call, 3)},
                    "feedback": "/walking/is_walking (state) + sim-port base pose (no odometry on the wire)",
                    "is_walking": [[round(t - t_start, 3), s] for t, s in states],
                    "walking_time_s": round(walked, 3),
                    "period_time_s": float(prm["period_time"]) / 1000.0, "period_wall_s": period,
                    "gait_periods_completed": completed,
                    "commanded": {"forward_m": round(commanded, 4),
                                  "derivation": f"{per_period:.4f} m per gait period (advance_per_period."
                                                f"x_move_amplitude x x_move_amplitude {amp} m) x {completed} "
                                                f"completed gait periods of {period:g} s (period_time / "
                                                "trajectory_step_s x servo_control_cycle: "
                                                "motions[walk].command.step_definition)"},
                    "measured": {"forward_m": round(fwd, 4), "left_m": round(lat, 4),
                                 "heading_drift_rad": round(drift, 4),
                                 "height_change_m": round(r1["pos"][2] - r0["pos"][2], 4)},
                    "rest": {"is_walking_last": states[-1][1] if states else None,
                             "travel_1_to_2s_after_stop_m": round(settle, 4),
                             "travel_during_stop_call_m": round(math.hypot(r_stop["pos"][0] - r0["pos"][0], r_stop["pos"][1] - r0["pos"][1]) - math.hypot(dx, dy), 4)},
                    "bound": {"figure": t_walk["figure"], "tolerance": t_walk["tolerance"],
                              "bound": round(b, 4), "drift": t_drift["tolerance"],
                              "rule": "forward > 0 and |forward - commanded| <= relative*commanded (commanded = "
                                      "advance_per_period.x_move_amplitude x x_move_amplitude per "
                                      "completed gait period); |heading drift| <= "
                                      "the drift tolerance; is_walking ends False; harness heuristics: body "
                                      f"height change <= {WALK_FALL_M} m (not fallen) and still (< {WALK_STILL_M} m "
                                      "from 1 s to 2 s) after the stop"},
                    "problems": problems}
        out.append(run_motion(ctx, "walk", do_walk))

        # ---------------- action group
        ag = motion_row("ainex", "action_group")

        def do_action():
            # the record's smoke example: no vendor group is playable from the pinned sources,
            # so the record names one of its estimated groups (smoke_example_basis)
            cmd = ag["command"]
            msg = dict(cmd["smoke_example"])
            basis = cmd.get("smoke_example_basis")
            groups_file = f"robots_specs/ainex/{cmd['estimated_groups']}" if cmd.get("estimated_groups") else None
            # the group's frames and the init pose, from the record: the controller's angles,
            # to which the control port's URDF joint readings are turned by the recorded
            # joint directions
            frames = ainex_group_frames(cmd, msg["data"])
            init = ainex_init_pose()
            dirs = ainex_joint_directions()
            lim = t_ag["tolerance"]["absolute"]
            body, standing = ainex_standing_height(t_stand)
            lim_h = t_stand["tolerance"]["absolute"]
            rb.advertise(ag["command"]["name"], ag["command"]["type"])
            time.sleep(0.8)
            rb.publish(ag["command"]["name"], msg)
            rec = ainex_play_and_judge(lambda: ainex_controller_angles(ctx.joints(), dirs), frames, init, lim)
            problems = rec.pop("problems")
            # standing at the init pose: the body's recorded standing height above the floor
            floor_z = float(ctx.sp.call("hello")["floor_z"])
            pose = (ctx.readings().get("bodies") or {}).get(body)
            height = None if pose is None else pose["pos"][2] - floor_z
            if height is None:
                problems.append(f"no reading of the body {body}")
            elif abs(height - standing) > lim_h:
                problems.append(f"{body} origin {height:.4f} m above the floor vs the recorded standing height "
                                f"{standing} m at the init pose (> {lim_h})")
            return {"wire": w["url"], "command": {"topic": cmd["name"], "type": cmd["type"], "message": msg,
                                                  "smoke_example_basis": basis,
                                                  "estimated_groups": groups_file},
                    "note": (f"'{msg['data']}' is an ESTIMATED action group ({groups_file}, smoke_example_basis "
                             f"{basis}), not vendor data: no vendor .d6a file is in a pinned source"
                             if basis == "estimate" else f"the record's smoke example ({basis})"),
                    "feedback": "none on the wire (interface feedback: []); judged by sim-port joint readings "
                                "and the body's pose",
                    "readings": "sim-port joint readings are URDF joint angles; each is judged as the "
                                "controller's angle, direction x reading (model.joint_directions), as the "
                                "frames and the init pose are",
                    "joint_directions": {"source": "robots_specs/ainex/ros.yml model.joint_directions",
                                         "negative": sorted(j for j, d in dirs.items() if d < 0)},
                    "frames": [{"time_ms": t, "offsets_rad": off} for t, off in frames],
                    "init_pose": {"parameter": "/ainex_controller/init_pose", "value": init},
                    **rec,
                    "standing": {"body": body, "height_above_floor_m": None if height is None else round(height, 4),
                                 "floor_z": floor_z, "recorded_m": standing,
                                 "figure": t_stand["figure"], "tolerance": t_stand["tolerance"]},
                    "bound": {"figure": t_ag["figure"], "tolerance": t_ag["tolerance"],
                              "rule": "in the controller's angles (the URDF readings x model.joint_directions): "
                                      "every frame target the group holds away from the init pose (a joint's "
                                      "target equal to the previous frame's, so held for a whole frame) is "
                                      "reached within the absolute tolerance; then every joint of the recorded "
                                      "init pose (/ainex_controller/init_pose) ends within the absolute tolerance "
                                      f"of it, at rest (harness heuristic: no joint moves > {AG_STILL_RAD} rad "
                                      f"between readings {AG_SAMPLE_S:g} s apart for {AG_QUIET_S:g} s), and the "
                                      f"{body} origin stands at the recorded standing height above the floor "
                                      "within its tolerance. Targets passed through within one frame are "
                                      "recorded (frame_targets_closest_rad), not judged: sampled control-port "
                                      "readings cannot catch them reliably"},
                    "problems": problems}
        out.append(run_motion(ctx, "action_group", do_action))
    finally:
        rb.close()
    return out


def so101_motions(ctx: Ctx) -> List[dict]:
    """The recorded JointTrajectory example (the five arm joints) and ParallelGripperCommand
    example on the vendor wire, judged by /joint_states and the action result against the
    recorded tolerances."""
    w = ctx.wire
    arm = motion_row("so101", "arm")
    grip = motion_row("so101", "gripper")
    t_arm = tolerance("so101", "arm joint final position")
    t_grip = tolerance("so101", "gripper final position")
    names = arm["command"]["example"]["joint_names"]
    target = arm["command"]["example"]["points"][0]["positions"]
    rb = Rosbridge(w["url"])
    out = []
    try:
        js = Latest(rb, "/joint_states")
        js.wait(20)

        def fb() -> Dict[str, float]:
            m = js.next()
            return dict(zip(m["name"], m["position"]))

        def fbv() -> Dict[str, float]:
            m = js.msg
            return dict(zip(m["name"], m.get("velocity") or [0.0] * len(m["name"])))

        rb.advertise(arm["command"]["name"], arm["command"]["type"])
        time.sleep(1.0)

        def do_arm():
            ex = arm["command"]["example"]
            msg = {"header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""},
                   "joint_names": names,
                   "points": [{"positions": target, "velocities": [], "accelerations": [],
                               "effort": [], "time_from_start": ex["points"][0]["time_from_start"]}]}
            before = fb()
            rb.publish(arm["command"]["name"], msg)
            lim = t_arm["tolerance"]["absolute"]
            res = wait_settled(fb, names, dict(zip(names, target)), lambda k: lim, SETTLE_S, still=STILL_RAD)
            vel = fbv()
            problems = []
            for k in names:
                if res["error"][k] > lim:
                    problems.append(f"{k}: {res['positions'][k]:.4f} vs {dict(zip(names, target))[k]} (> {lim})")
            vmax = max(abs(vel.get(k, 0.0)) for k in names)
            if vmax >= REST_SPEED_RADPS:
                problems.append(f"not at rest: |velocity| {vmax:.4f} rad/s")
            if not res["settled"]:
                problems.append("did not settle at the goal")
            sim = ctx.joints()
            return {"wire": w["url"], "command": {"topic": arm["command"]["name"],
                                                  "type": arm["command"]["type"], "message": msg},
                    "feedback": "/joint_states (joint_state_broadcaster: measured positions/velocities)",
                    "commanded": dict(zip(names, target)),
                    "before": rounded({k: before[k] for k in names}),
                    "measured": rounded({k: res["positions"][k] for k in names}),
                    "error": rounded(res["error"]),
                    "velocity_after": rounded({k: vel.get(k) for k in names}),
                    "sim_readings_crosscheck": rounded({k: sim[k] for k in names}),
                    "bound": {"figure": t_arm["figure"], "tolerance": t_arm["tolerance"],
                              "rule": "every joint within the absolute tolerance of the goal; at rest = "
                                      f"|velocity| < {REST_SPEED_RADPS} rad/s (end_state: stopped_velocity_tolerance)"},
                    "settle_time_s": res["t_s"], "problems": problems}

        def do_grip():
            ex = grip["command"]["example"]
            before = fb()["gripper_joint"]
            want = float(ex["command"]["position"][0])
            if abs(before - want) < 0.2:   # already there: close instead, so the jaw moves
                want = 0.0
            goal = {"command": {"name": ex["command"]["name"], "position": [want],
                                "velocity": [], "effort": []}}
            res = rb.action(grip["command"]["name"], grip["command"]["type"], goal, timeout=30)
            lim = t_grip["tolerance"]["absolute"]
            st = wait_settled(fb, ["gripper_joint"], {"gripper_joint": want}, lambda k: lim, SETTLE_S, still=STILL_RAD)
            vel = fbv().get("gripper_joint", 0.0)
            values = res.get("values") or {}
            problems = action_problems(res, "gripper")
            if st["error"]["gripper_joint"] > lim:
                problems.append(f"gripper_joint {st['positions']['gripper_joint']:.4f} vs {want} (> {lim})")
            if abs(vel) >= REST_SPEED_RADPS:
                problems.append(f"gripper not at rest ({vel:.4f} rad/s)")
            return {"wire": w["url"], "command": {"action": grip["command"]["name"],
                                                  "type": grip["command"]["type"], "goal": goal},
                    "feedback": "action result + /joint_states gripper_joint",
                    "commanded": {"gripper_joint": want}, "before": {"gripper_joint": round(before, 4)},
                    "action_result": values,
                    "measured": {"gripper_joint": round(st["positions"]["gripper_joint"], 4)},
                    "error": round(st["error"]["gripper_joint"], 4),
                    "velocity_after": vel,
                    "sim_readings_crosscheck": {"gripper_joint": round(ctx.joints()["gripper_joint"], 4)},
                    "bound": {"figure": t_grip["figure"], "tolerance": t_grip["tolerance"],
                              "rule": "action succeeds and gripper_joint within the absolute tolerance; at rest"},
                    "problems": problems}

        out.append(run_motion(ctx, "arm", do_arm))
        out.append(run_motion(ctx, "gripper", do_grip))
    finally:
        rb.close()
    return out


#: Each robot's smoke run (workspace spec §3's list): a robot of the registry without one
#: fails its case (a missing smoke run is a defect).
SMOKE = {
    "myagv": drive_motions,
    "rosmaster_x3_plus": lambda ctx: drive_motions(ctx) + rosmaster_arm_motions(ctx),
    "rebot_b601_rs": rebot_b601_rs_motions,
    "so101": so101_motions,
    "ainex": ainex_motions,
}


def smoke(ctx: Ctx) -> List[dict]:
    if ctx.rid not in SMOKE:
        raise KeyError(f"no smoke run defined for {ctx.rid}")
    return SMOKE[ctx.rid](ctx)


# =========================================================================== cameras


def topic_file(topic: str) -> str:
    return "cam__" + topic.strip("/").replace("/", "__") + ".png"


def required_cameras(rid: str) -> List[dict]:
    """The robot's cameras not marked `optional` (interface file `sensors.cameras`)."""
    return [c for c in (interface(rid).get("sensors") or {}).get("cameras") or []
            if not c.get("optional")]


def capture_cameras(rid: str, wire: dict, outdir: Path, say) -> List[dict]:
    res, cams = [], required_cameras(rid)
    if not cams:
        return res
    rb = Rosbridge(wire["url"])
    try:
        for c in cams:
            topic = c["image_topic"]
            rec = {"wire": wire["url"], "camera": c["id"], "topic": topic,
                   "recorded": {"encoding": c["encoding"], "width": c["width"],
                                "height": c["height"], "frame_id": c["frame_id"]}}
            box = []
            rb.subscribe(topic, lambda m: box.append((time.monotonic(), m)), throttle_rate=300)
            t0 = time.monotonic()
            while len(box) < 2 and time.monotonic() - t0 < 20:
                time.sleep(0.05)
            rb.unsubscribe(topic)
            if not box:
                rec.update({"pass": False, "problems": ["no image on the wire within 20 s"]})
                res.append(rec)
                say(f"    camera {topic}: FAIL (no image)")
                continue
            try:
                d = decode_image(box[-1][1])
            except Exception as exc:
                rec.update({"pass": False, "problems": [f"decode failed: {exc!r}"]})
                res.append(rec)
                continue
            fn = topic_file(topic)
            (outdir / fn).write_bytes(png_bytes(d["rgb"]))
            info = d["info"]
            problems = [f"{k} {info.get(k)!r} != recorded {c[k]!r}"
                        for k in ("encoding", "width", "height", "frame_id") if info.get(k) != c[k]]
            if len(box) < 2:
                problems.append("only one frame within 20 s")
            if info["std"] < CAMERA_MIN_STD:
                problems.append(f"picture is flat (std {info['std']})")
            rec.update({"file": fn, "frames_seen": len(box), "message": info,
                        "pass": not problems, "problems": problems})
            say(f"    camera {topic}: {'PASS' if not problems else 'FAIL ' + str(problems)} -> {fn}")
            res.append(rec)
    finally:
        rb.close()
    return res


# =========================================================================== fleet


def fleet_checks(rid: str, w: dict, outdir: Path, say) -> List[dict]:
    """`robot_console.fleet --expect <id>` for the console profile naming the robot, if any."""
    res = []
    for pid in [p for p in console_profiles() if p == rid]:
        cmd = [str(CONSOLE / "python.sh"), "-m", "robot_console.fleet", "--url", w["url"],
               "--expect", pid]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=300)
            text, code = p.stdout, p.returncode
        except subprocess.TimeoutExpired as exc:
            text, code = (exc.stdout or "") + "\n[timed out after 300 s]", None
        fn = f"fleet_{pid}.txt"
        rel = "robot_console/python.sh " + " ".join(cmd[1:])
        (outdir / fn).write_text(f"$ {rel}\n# started {dt.datetime.fromtimestamp(t0).isoformat(timespec='seconds')}"
                                 f", took {time.time() - t0:.1f} s\n{text}\n# exit code: {code}\n")
        ok = code == 0
        res.append({"profile": pid, "wire": w["url"], "command": rel, "exit_code": code,
                    "file": fn, "pass": ok, "summary": text.strip().splitlines()[-1] if text.strip() else ""})
        say(f"    fleet --expect {pid} on {w['url']}: exit {code}")
    return res


# =========================================================================== a case


def iso(t: Optional[float] = None) -> str:
    return dt.datetime.fromtimestamp(t or time.time()).astimezone().isoformat(timespec="seconds")


#: The simulation's real-time-factor window, s, and the factor below which it warns (simulator
#: spec §3 Timing); the `rtf` reply states both, and its values are the ones used.
RTF_WINDOW_S = 10.0
RTF_WARN_BELOW = 0.90


def rtf_since(sp, since: float, until: float, wait: float) -> dict:
    """The control port's documented `rtf` operation (simulator/README.md) asked with
    `since` (epoch s): every completed window ending at or after it, `[[wall start, wall end,
    rtf], ...]`, with `window_s` and `warn_below`. With `wait` > 0 it is asked again, about
    once a second, until a completed window ends at or after `until` or `wait` s have passed."""
    t0 = time.monotonic()
    while True:
        reply = sp.call("rtf", since=since)
        windows = reply.get("windows") or []
        if (windows and max(float(w[1]) for w in windows) >= until) or time.monotonic() - t0 >= wait:
            return reply
        time.sleep(1.0)


def rtf_judgement(reply: dict, a: float, b: float) -> dict:
    """The real-time factor over the collection [a, b] (epoch s) from an `rtf` reply: the
    completed windows overlapping it, those below the reply's `warn_below`, and whether they
    cover it (the first starts at or before `a`, the last ends at or after `b`)."""
    below = float(reply.get("warn_below", RTF_WARN_BELOW))
    windows = sorted((float(s), float(e), float(r)) for s, e, r in reply.get("windows") or []
                     if float(e) > a and float(s) < b)
    covered = bool(windows) and windows[0][0] <= a and windows[-1][1] >= b
    return {"operation": "rtf", "since": a, "window_s": reply.get("window_s", RTF_WINDOW_S),
            "warn_below": below, "covered": covered,
            "windows": [[iso(s), iso(e), r] for s, e, r in windows],
            "low": [{"window_start": iso(s), "window_end": iso(e), "rtf": r}
                    for s, e, r in windows if r < below]}


def run_case(engine: str, robot: dict, out_root: Path, args, say) -> dict:
    rid = robot["id"]
    mobile = robot["kind"] != "arm"
    placement = "floor" if mobile else "worktop"
    outdir = out_root / engine / rid
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)
    case = {"robot": rid, "name": robot["name"], "kind": robot["kind"], "engine": engine,
            "placement": placement, "started": iso(), "items": {}, "notes": []}
    say(f"== case {engine}/{rid} ({placement})")
    case["host_load_before"] = wait_low_load(args.max_load, args.max_wait, say)
    sim = spawn = None
    sp = rtf_reply = None
    t_collect = None
    sim_log = outdir / "simulation.log"
    try:
        if not port_free(args.sim_port) or not port_free(args.port):
            raise RuntimeError(f"port {args.sim_port} or {args.port} is taken")
        sim = Proc([str(SIM / "kitchen.sh"), "start", "--engine", engine,
                    "--sim-port", str(args.sim_port)], sim_log)
        sim.wait_for("simulation ready", 600)
        case["simulation_command"] = f"simulator/kitchen.sh start --engine {engine} --sim-port {args.sim_port}"
        sp = SimPort(args.sim_port)
        hello = sp.call("hello")
        case["scene"] = hello["scene"]
        if hello["engine"] != engine:
            raise RuntimeError(f"simulation reports engine {hello['engine']}")
        spawn_cmd = [str(SIM / "spawn.sh"), rid, "--placement", placement,
                     "--sim-port", str(args.sim_port), "--port", str(args.port)]
        case["spawn_command"] = "simulator/spawn.sh " + " ".join(spawn_cmd[1:])
        spawn = Proc(spawn_cmd, outdir / "spawn.log")
        case["readiness_line"] = spawn.wait_for("spawn ready:", 900)
        wires = parse_ready(case["readiness_line"])
        if [w["robot"] for w in wires] != [rid]:
            raise RuntimeError(f"the readiness line names {wires}, not one wire of {rid}")
        wire = case["wire"] = wires[0]
        case["ports"] = {"wire": wire["port"], "sim_port": args.sim_port}
        # let the spawn's recompile transient pass out of the RTF window before collecting
        time.sleep(args.settle)
        t_collect = [time.time(), None]
        row = next(r for r in sp.call("robots")["robots"] if r["id"] == rid)
        case["spawned"] = {k: row.get(k) for k in ("state", "placement", "xyz", "yaw", "ports",
                                                   "staged", "cleared")}
        staged = {n: o["body"] for n, o in (row.get("staged") or {}).items()}
        if staged:
            case["spawned"].update(cleared_lists(sp, row))
            sw = case["spawned"]
            say(f"    worktop objects: {', '.join(staged)}; cleared at start for them: "
                f"{', '.join(sw['cleared_at_start']) or 'none'}; cleared for this arm: "
                f"{', '.join(sw['cleared_for_arm']) or 'none'}")

        # scene picture (an arm's: with the objects staged around it in view)
        view = choose_view(sp, rid, mobile, staged)
        case["view"] = view
        sc = render(sp, view, outdir / "scene.png")
        case["items"]["scene"] = {"file": "scene.png", **sc,
                                  "pass": sc["width"] == 1280 and sc["height"] == 720
                                  and sc["std"] > SCENE_MIN_STD}
        if staged:
            case["items"]["scene"]["worktop_objects_shown"] = objects_in_picture(sp, view, staged)
        say(f"    scene.png ({view.get('_context_m')} m context"
            + (f"; objects shown: {case['items']['scene']['worktop_objects_shown']}" if staged else "")
            + ")")

        # cameras on the wire
        case["items"]["cameras"] = capture_cameras(rid, wire, outdir, say)

        # the console's check
        case["items"]["fleet"] = fleet_checks(rid, wire, outdir, say)

        # the motion smoke run
        ctx = Ctx(rid, sp, wire, outdir, view, say)
        motions = smoke(ctx)
        sm = {"robot": rid, "engine": engine, "scene": case["scene"],
              "bounds_note": "Bounds are the tolerances recorded in robots_specs/<id>/ros*.yml; a recorded "
                             "{relative, absolute} pair bounds |measured - commanded| by "
                             "max(relative*|commanded|, absolute). Commands are each robot's recorded "
                             "command (its interface file's motions[].command and example) through the "
                             "vendor wire; feedback is the recorded feedback, or the simulation's "
                             "control-port readings where the interface records none.",
              "motions": motions}
        (outdir / "smoke.json").write_text(json.dumps(sm, indent=1, default=str))
        case["items"]["smoke"] = {"file": "smoke.json", "pass": all(m["pass"] for m in motions),
                                  "motions": {m["name"]: m["pass"] for m in motions}}
        t_collect[1] = time.time()
        # the completed RTF windows over the collection, up to the one covering its end,
        # before the robot is removed (the documented `rtf` operation, since its start)
        rtf_reply = rtf_since(sp, t_collect[0], t_collect[1], wait=2 * RTF_WINDOW_S + 5.0)
    except Exception as exc:
        case["error"] = f"{exc!r}"
        case["traceback"] = traceback.format_exc()[-4000:]
        say(f"    ERROR {exc!r}")
    finally:
        if t_collect:
            if t_collect[1] is None:
                t_collect[1] = time.time()
            case["collection"] = {"from": iso(t_collect[0]), "to": iso(t_collect[1])}
            if rtf_reply is None and sp is not None:
                try:
                    rtf_reply = rtf_since(sp, t_collect[0], t_collect[1], wait=0.0)
                except Exception as exc:
                    case["rtf_error"] = f"{exc!r}"
            if rtf_reply is not None:
                rtf = case["rtf"] = rtf_judgement(rtf_reply, *t_collect)
                case["rtf_low_windows_during_collection"] = rtf["low"]
                case["rtf_windows_cover_collection"] = rtf["covered"]
        if sp is not None:
            sp.close()
        if spawn is not None:
            case["spawn_exit_code"] = spawn.stop()
        if sim is not None:
            case["simulation_exit_code"] = sim.stop()
            wait_port_free(args.sim_port)
        case["containers_left"] = docker_left(args.sim_port)
    log = sim_log.read_text(errors="replace") if sim_log.exists() else ""
    case["rtf_warnings"] = [ln for ln in log.splitlines() if "real-time factor" in ln]
    case["finished"] = iso()
    it = case["items"]
    spawned = case.get("spawned") or {}
    smoke_run = it.get("smoke", {}).get("motions") or {}
    checks = {
        # a case runs on the engine's default scene (workspace spec §3)
        "default_scene": case.get("scene") == DEFAULT_SCENES[engine],
        "placement": spawned.get("placement") == placement,
        "scene": bool(it.get("scene", {}).get("pass")),
        "cameras": all(c.get("pass") for c in it.get("cameras", [])) and
                   len(it.get("cameras", [])) == len(required_cameras(rid)),
        # the console profile naming the robot, if any (workspace spec §3)
        "fleet": sorted(f["profile"] for f in it.get("fleet", [])) ==
                 sorted(p for p in console_profiles() if p == rid)
                 and all(f["pass"] for f in it.get("fleet", [])),
        "smoke": bool(it.get("smoke", {}).get("pass")),
        # every motion of workspace spec §3's list, as the robot records it, was run
        "smoke_covers_recorded_motions": set(required_motions(rid)) <= set(smoke_run),
        # nothing collected below real time (simulator spec §3 Timing: no claim of the
        # acceptance bounds for such an interval), by the `rtf` windows covering the collection
        "real_time": "collection" in case and "rtf" in case
                     and not case.get("rtf_low_windows_during_collection")
                     and bool(case.get("rtf_windows_cover_collection")),
        "spawn_clean_exit": case.get("spawn_exit_code") == 0 and not case["containers_left"],
    }
    if not mobile:
        # an arm on the worktop stands among the six worktop objects (simulator spec §2.3),
        # which the scene picture shows (workspace spec §3); the case records the scene
        # objects cleared for them -- at start and for this arm -- which the `robots` answer
        # names and which are held under the scene
        checks["worktop_objects"] = sorted(spawned.get("staged") or {}) == sorted(WORKTOP_OBJECTS) \
            and isinstance(spawned.get("cleared"), list) \
            and isinstance(spawned.get("cleared_at_start"), list) \
            and isinstance(spawned.get("cleared_for_arm"), list) \
            and spawned.get("cleared_named_by_robots") is True \
            and spawned.get("cleared_held_under_scene") is True
        shown_ = it.get("scene", {}).get("worktop_objects_shown") or {}
        checks["worktop_objects_in_picture"] = sorted(shown_) == sorted(WORKTOP_OBJECTS) \
            and all(shown_.values())
    case["checks"] = checks
    case["pass"] = "error" not in case and all(checks.values())
    # evidence collected while the simulation ran below real time is retried (main loop)
    case["rtf_clean"] = bool(case.get("rtf_windows_cover_collection")) \
        and not case.get("rtf_low_windows_during_collection")
    (outdir / "case.json").write_text(json.dumps(case, indent=1, default=str))
    say(f"== {engine}/{rid}: {'PASS' if case['pass'] else 'FAIL'} {checks}"
        + ("" if case["rtf_clean"] else f" (RTF below 0.90 during collection: "
                                         f"{case.get('rtf_low_windows_during_collection')}, windows "
                                         f"cover it: {case.get('rtf_windows_cover_collection')})"))
    return case


# =========================================================================== index


def write_index(out_root: Path) -> dict:
    robots = {r["id"]: r for r in registry()}
    cases = []
    for engine in ENGINES:
        for rid in robots:
            p = out_root / engine / rid / "case.json"
            if not p.exists():
                cases.append({"engine": engine, "robot": rid, "pass": False, "missing": True})
                continue
            c = json.loads(p.read_text())
            d = f"{engine}/{rid}"
            hist = []
            hdir = out_root / engine / rid / "history"
            if hdir.exists():
                for h in sorted(hdir.glob("*/case.json")):
                    hc = json.loads(h.read_text())
                    hist.append({"dir": str(h.parent.relative_to(out_root)), "started": hc.get("started"),
                                 "pass": hc.get("pass"), "checks": hc.get("checks"),
                                 "rtf_clean": hc.get("rtf_clean"),
                                 "rtf_low_windows": hc.get("rtf_low_windows_during_collection"),
                                 "error": hc.get("error"), "host_load_before": hc.get("host_load_before"),
                                 "rtf_warnings": len(hc.get("rtf_warnings") or [])})
            cams = [x.get("file") for x in c["items"].get("cameras", []) if x.get("file")]
            motion_pics = sorted(x.name for x in (out_root / d).glob("motion_*.png"))
            cases.append({
                "engine": engine, "robot": rid, "name": c.get("name"), "kind": c.get("kind"),
                "scene": c.get("scene"), "placement": c.get("placement"), "pass": c.get("pass"),
                "checks": c.get("checks"), "error": c.get("error"),
                "dir": d, "scene_png": f"{d}/scene.png" if (out_root / d / "scene.png").exists() else None,
                "camera_pngs": [f"{d}/{x}" for x in cams],
                "motion_pngs": [f"{d}/{x}" for x in motion_pics],
                "smoke": f"{d}/smoke.json", "motions": c["items"].get("smoke", {}).get("motions"),
                "fleet": [{"profile": f["profile"], "exit_code": f.get("exit_code"), "pass": f["pass"],
                           "file": f"{d}/{f['file']}" if f.get("file") else None}
                          for f in c["items"].get("fleet", [])],
                "readiness_line": c.get("readiness_line"), "ports": c.get("ports"),
                "staged": sorted(((c.get("spawned") or {}).get("staged") or {})),
                "cleared": (c.get("spawned") or {}).get("cleared") or [],
                "cleared_at_start": (c.get("spawned") or {}).get("cleared_at_start") or [],
                "cleared_for_arm": (c.get("spawned") or {}).get("cleared_for_arm") or [],
                "started": c.get("started"), "finished": c.get("finished"),
                "host_load_before": c.get("host_load_before"),
                "rtf_warnings": len(c.get("rtf_warnings") or []),
                "rtf_clean": c.get("rtf_clean"),
                "rtf_low_windows": c.get("rtf_low_windows_during_collection"),
                "rtf_covered": c.get("rtf_windows_cover_collection"),
                "collection": c.get("collection"),
                "earlier_attempts": hist,
            })
    idx = {"generated": iso(), "generator": "tests/evidence.py",
           "robots": list(robots), "engines": ENGINES, "cases": cases,
           "all_pass": all(c.get("pass") for c in cases)}
    (out_root / "index.json").write_text(json.dumps(idx, indent=1, default=str))

    L = ["# Evidence index", "",
         f"Generated {idx['generated']} by `tests/evidence.py` (workspace spec §3). "
         "One case per robot of the robot registry (the robot files `robots_specs/<id>.md`) "
         "per engine, on the engine's "
         "default scene (`simulator/kitchen.sh start --engine <engine>`), spawned with "
         "`simulator/spawn.sh` (mobile robots on the floor, arms on the worktop).", "",
         f"**Overall: {'PASS' if idx['all_pass'] else 'FAIL'}** "
         f"({sum(1 for c in cases if c.get('pass'))}/{len(cases)} cases pass)", "",
         "| Engine | Robot | Scene | Placement | Result | Picture | Cameras | Smoke run | Console check | Attempts |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in cases:
        if c.get("missing"):
            L.append(f"| {c['engine']} | `{c['robot']}` | | | **MISSING** | | | | | |")
            continue
        sc = (f"<a href=\"{c['scene_png']}\"><img src=\"{c['scene_png']}\" width=\"160\"></a> "
              f"[scene.png]({c['scene_png']})") if c["scene_png"] else "missing"
        cams = "<br>".join(f"[{Path(x).name}]({x})" for x in c["camera_pngs"]) or "none recorded"
        mot = c.get("motions") or {}
        sm = f"[smoke.json]({c['smoke']}): " + ", ".join(f"{k} {'pass' if v else '**FAIL**'}" for k, v in mot.items())
        fl = "<br>".join(f"[{f['profile']}]({f['file']}) exit {f['exit_code']}" for f in c["fleet"]) or "none"
        att = 1 + len(c["earlier_attempts"])
        res = "PASS" if c["pass"] else "**FAIL**"
        L.append(f"| {c['engine']} | `{c['robot']}` | {c['scene']} | {c['placement']} | {res} | {sc} | "
                 f"{cams} | {sm} | {fl} | {att} |")
    L += ["", "## How a case is judged", "",
          "* **Scene**: the simulation reports the engine's default scene "
          f"({', '.join(f'{e} `{s}`' for e, s in DEFAULT_SCENES.items())}) and the robot at its placement.",
          "* **Scene picture**: an offscreen 1280x720 render through the simulation's control port, "
          "from a viewpoint with a clear line of sight to the robot (checked with a depth render).",
          "* **Camera pictures**: one frame of every camera not marked `optional` in the robot's "
          "interface file (`robots_specs/<id>/ros*.yml`), taken off the vendor wire through rosbridge "
          "and decoded from its `sensor_msgs/Image` (depth colourised: near red, far blue, no return black); "
          "its encoding, size and frame id must be the recorded ones.",
          "* **Smoke run** (`smoke.json`): each motion uses the robot's recorded command (interface file "
          "`motions[].command` and its example) on the vendor wire; a drive or walk is followed by the "
          "recorded stop. A motion passes when the recorded feedback (or, where the interface records "
          "none, the control port's joint/pose readings) shows the commanded displacement within the "
          "tolerance recorded in the interface file -- a `{relative, absolute}` pair bounds "
          "|measured - commanded| by max(relative x |commanded|, absolute) -- and the robot is at rest "
          "afterwards. Each motion in `smoke.json` names its bound and rule. Every motion the "
          "robot records is run (workspace spec §3's list: a drive as forward, back, left, right "
          "and turn; each head joint; walk; arm; gripper; action group). Base motions: 0.25 m "
          "forward/back and 0.20 m left/right at 0.2 m/s and a 1 rad turn at 0.5 rad/s; the AiNex "
          f"walks {AINEX_WALK_S:g} s with the recorded example's step, its commanded displacement "
          "advance_per_period.x_move_amplitude times x_move_amplitude per completed gait period, a "
          "period lasting period_time / trajectory_step_s servo frames (the record's step "
          "definition); all within "
          "the placement's guaranteed travel. The AiNex action group is its record's `smoke_example`, "
          "an estimated group (`smoke_example_basis: estimate`, robots_specs/ainex/action_groups.yml): "
          "no vendor group is in a pinned source. The interface records no feedback for it, so the "
          "control port's joint readings judge it against the record. The frames and the init pose are "
          "the controller's angles and the readings URDF joint angles, so each reading is judged as "
          "direction x reading, with the record's `model.joint_directions` (URDF angle = direction x "
          "controller angle): every frame target the group "
          "holds away from the init pose (a joint's target equal to the previous frame's) is reached, "
          "then every joint ends at the recorded init pose (`/ainex_controller/init_pose`), both "
          "within the recorded action-group tolerance, and the body stands at the recorded standing "
          "height above the floor within its tolerance.",
          "* **Console check**: `robot_console/python.sh -m robot_console.fleet --url <wire> --expect <profile>` "
          "for the console profile naming the robot, if any; exit 0 is the console's own verdict.",
          "* **Real time**: the control port's documented `rtf` operation, asked with `since` = the "
          "collection's start once a window has completed after its end, lists the completed "
          "real-time-factor windows (10 s each); those overlapping the collection cover it and none "
          "is below the reply's `warn_below` (0.90): below it no acceptance bound can be claimed "
          "(simulator spec §3 Timing).",
          "* **Harness heuristics**: where a robot's record gives no figure, the harness judges by "
          "these thresholds of its own (not recorded acceptance bounds): "
          + "; ".join(HEURISTICS) + ".",
          "* A case also requires `spawn.sh` to exit 0 on SIGINT with no container left.",
          "* **Worktop objects** (an arm on the worktop): the arm stands among the six worktop "
          f"objects ({', '.join(WORKTOP_OBJECTS)}; simulator spec §2.3); the scene "
          "picture shows each of them (projected into the view and reached by a depth render), and "
          "the case records them and the scene objects cleared for them: those the scene cleared "
          "for them at start (the control port's `scene` answer) and those cleared for the arm, "
          "every one named by the `robots` answer and held under the scene.",
          "", "## Cases", ""]
    for c in cases:
        if c.get("missing"):
            continue
        L.append(f"### {c['engine']} / {c['robot']} — {'PASS' if c['pass'] else 'FAIL'}")
        L.append("")
        L.append(f"* Readiness: `{c['readiness_line']}`")
        if c.get("staged"):
            L.append(f"* Worktop objects staged: {', '.join(c['staged'])}; scene objects cleared "
                     "at start for the six objects: "
                     + (", ".join(f"`{n}`" for n in c["cleared_at_start"]) or "none")
                     + "; cleared for this arm: "
                     + (", ".join(f"`{n}`" for n in c["cleared_for_arm"]) or "none"))
        low = c.get("rtf_low_windows") or []
        L.append(f"* Started {c['started']}, finished {c['finished']}; host load (1 min) before "
                 f"{(c.get('host_load_before') or {}).get('load1')}; real-time factor during the "
                 f"collection: " + ("never below 0.90" if c.get("rtf_clean") else
                                    "below 0.90 in " + ", ".join(f"{w['rtf']} (window ending {w['window_end']})" for w in low)
                                    if low else "not established (the `rtf` windows do not cover it)")
                 + f"; RTF warnings in the whole simulation log {c['rtf_warnings']}")
        L.append(f"* Checks: {c['checks']}" + (f"; error: `{c['error']}`" if c.get("error") else ""))
        L.append(f"* Details: [case.json]({c['dir']}/case.json), [smoke.json]({c['smoke']}), "
                 f"[spawn.log]({c['dir']}/spawn.log), [simulation.log]({c['dir']}/simulation.log)")
        for h in c["earlier_attempts"]:
            L.append(f"* Earlier attempt {h['started']}: {'PASS' if h['pass'] else 'FAIL'} "
                     f"(load {(h.get('host_load_before') or {}).get('load1')}, RTF warnings {h['rtf_warnings']}, "
                     f"RTF below 0.90 during collection: {h.get('rtf_low_windows') or 'no'}, "
                     f"checks {h['checks']}{', error ' + str(h['error']) if h.get('error') else ''}) — "
                     f"[{h['dir']}]({h['dir']}/case.json)")
        L.append("")
        pics = [c["scene_png"]] + c["camera_pngs"]
        L.append(" ".join(f"<img src=\"{p}\" width=\"240\">" for p in pics if p))
        L.append("")
        if c["motion_pngs"]:
            L.append("Motions (before / after):")
            L.append("")
            mp = c["motion_pngs"]
            names = sorted({Path(p).name[len("motion_"):].rsplit("_", 1)[0] for p in mp})
            for n in names:
                b = f"{c['dir']}/motion_{n}_before.png"
                a = f"{c['dir']}/motion_{n}_after.png"
                L.append(f"* `{n}`: <img src=\"{b}\" width=\"200\"> <img src=\"{a}\" width=\"200\">")
            L.append("")
    (out_root / "index.md").write_text("\n".join(L) + "\n")
    return idx


# =========================================================================== main


def run_case_keeping_history(engine: str, robot: dict, out_root: Path, args, say) -> dict:
    """run_case, keeping every earlier failing attempt of the case (and its own history)
    under `<case>/history/<started>/`: the index lists them beside the latest result."""
    case_dir = out_root / engine / robot["id"]
    staging = out_root / f".staging-{engine}-{robot['id']}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    if (case_dir / "history").exists():
        shutil.move(str(case_dir / "history"), str(staging / "history"))
    if (case_dir / "case.json").exists():
        old = json.loads((case_dir / "case.json").read_text())
        if not old.get("pass") or not old.get("rtf_clean", True):
            (staging / "history").mkdir(exist_ok=True)
            stamp = re.sub(r"[^0-9T+-]", "", old.get("started", "earlier"))
            shutil.move(str(case_dir), str(staging / "history" / stamp))
    case = run_case(engine, robot, out_root, args, say)
    if (staging / "history").exists():
        shutil.move(str(staging / "history"), str(case_dir / "history"))
    shutil.rmtree(staging, ignore_errors=True)
    return case


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the workspace evidence (workspace spec §3).")
    ap.add_argument("--engine", action="append", choices=ENGINES, help="engine(s); default both")
    ap.add_argument("--robot", action="append", help="robot id(s); default every recorded robot")
    ap.add_argument("--out", default=str(REPO / "evidences"), help="output directory")
    ap.add_argument("--sim-port", type=int, default=9080)
    ap.add_argument("--port", type=int, default=9090, help="rosbridge port of the robot's wire")
    ap.add_argument("--max-load", type=float, default=float(os.cpu_count() or 8) * 0.5,
                    help="wait before a case until the 1-min load average is at most this")
    ap.add_argument("--max-wait", type=float, default=1800.0, help="longest wait for low load, s")
    ap.add_argument("--retries", type=int, default=1,
                    help="re-run a failed case this many times (after waiting for low load)")
    ap.add_argument("--settle", type=float, default=12.0,
                    help="wait after the readiness line before collecting, s")
    ap.add_argument("--index-only", action="store_true", help="only rebuild the index")
    args = ap.parse_args(argv)
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    logf = open(out_root / "evidence_run.log", "a")

    def say(msg: str):
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if args.index_only:
        idx = write_index(out_root)
        say(f"index: {sum(1 for c in idx['cases'] if c.get('pass'))}/{len(idx['cases'])} pass")
        return 0 if idx["all_pass"] else 1
    robots = registry()
    ids = [r["id"] for r in robots]
    for r in args.robot or []:
        if r not in ids:
            ap.error(f"unknown robot id {r!r}; recorded: {', '.join(ids)}")
    sel = [r for r in robots if not args.robot or r["id"] in args.robot]
    for engine in args.engine or ENGINES:
        for robot in sel:
            for attempt in range(1 + args.retries):
                case = run_case_keeping_history(engine, robot, out_root, args, say)
                if case["pass"] and case["rtf_clean"]:
                    break
                if attempt < args.retries:
                    say(f"  {engine}/{robot['id']} {'failed' if not case['pass'] else 'ran below real time'}; "
                        "re-running once the load is low")
                    time.sleep(30)
            write_index(out_root)
    idx = write_index(out_root)
    say(f"index: {sum(1 for c in idx['cases'] if c.get('pass'))}/{len(idx['cases'])} pass -> "
        f"{out_root / 'index.md'}")
    return 0 if idx["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
