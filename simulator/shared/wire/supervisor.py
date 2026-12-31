#!/usr/bin/env python3
"""A wire container's entry point: one robot interface on one ROS graph with
rosbridge_suite.

It attaches to the simulation with the spawn's token, starts the ROS graph (ROS 1: a
master; ROS 2: nothing to start), sets the recorded parameters, starts rosbridge_websocket
and rosapi on the wire port, then every node of the robot's wire plan (`robots/<id>.py`): the
stock ROS packages the recorded boot runs where they need no hardware, and the simulated
drivers for the rest. When every recorded node, topic, service and action is on the graph,
every one-shot step of the plan (such as a controller spawner, which exits once its
controllers are active) has succeeded and every recorded periodic output has delivered its
first sample (`first_samples.py`), it prints RSIM-WIRE-READY. It exits -- and the
container with it -- when the simulation removes the robot or ends.
"""

from __future__ import annotations

import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import xmlrpc.client
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
from rosbridge_client import wait_for  # noqa: E402

READY_MARK = "RSIM-WIRE-READY"
WIRE_PORT = int(os.environ.get("RSIM_WIRE_PORT", "9090"))
procs: list = []
stopping = threading.Event()


def log(msg):
    print(f"[wire] {msg}", flush=True)


def ros_env() -> dict:
    e = dict(os.environ)
    e.setdefault("ROS_MASTER_URI", "http://127.0.0.1:11311")
    e.setdefault("ROS_HOSTNAME", "127.0.0.1")
    e["PYTHONPATH"] = f"{HERE}:{HERE.parent}:" + e.get("PYTHONPATH", "")
    return e


OVERLAYS: list = []


def source_cmd(cmd) -> list:
    """Run a command inside the ROS environment (and the image's and plan's overlays)."""
    distro = os.environ.get("ROS_DISTRO", "noetic")
    overlays = ["/opt/rsim_ws/install/setup.bash", "/opt/rsim_ws/devel/setup.bash"] + OVERLAYS
    line = f"source /opt/ros/{distro}/setup.bash; "
    for ov in overlays:
        line += f"if [ -f {ov} ]; then source {ov}; fi; "
    import shlex

    return ["bash", "-c", line + "exec " + " ".join(shlex.quote(str(c)) for c in cmd)]


def start(name: str, cmd, env=None):
    log(f"starting {name}: {' '.join(map(str, cmd))[:200]}")
    p = subprocess.Popen(source_cmd(cmd), env=env or ros_env(), start_new_session=True)
    procs.append((name, p))
    return p


def stop_all():
    stopping.set()
    for name, p in reversed(procs):
        try:
            os.killpg(p.pid, signal.SIGINT)
        except OSError:
            pass
    deadline = time.time() + 4
    for name, p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass


def wait_master(timeout=30):
    m = xmlrpc.client.ServerProxy("http://127.0.0.1:11311")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            m.getSystemState("/rsim")
            return m
        except OSError:
            time.sleep(0.2)
    raise SystemExit("the ROS master did not start")


def main() -> int:
    robot = common.owner()
    iface = common.interface(robot)
    dialect = iface["dialect"]
    link = common.SimLink(on_lost=lambda: (log("the simulation removed the robot; exiting"),
                                           stop_all(), os._exit(0)))
    log(f"attached to the simulation as {link.robot_id} "
        f"({dialect} {iface.get('ros_distribution')})")
    module = importlib.import_module(f"robots.{robot.id}")
    plan = module.plan(robot, iface, link.describe)

    def on_signal(signum, frame):
        stop_all()
        os._exit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    for step in plan.prepare:
        log(f"preparing: {step[:200]}")
        res = subprocess.run(["bash", "-c", step])
        if res.returncode != 0:
            log("preparing the wire failed")
            return 1
    OVERLAYS.extend(plan.overlays)

    if dialect == "ros1":
        start("roscore", ["roscore", "-p", "11311"])
        master = wait_master()
        # roscore sets /run_id once it has started /rosout; launches wait for it.
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                master.getParam("/rsim", "/run_id")
                if master.lookupNode("/rsim", "/rosout")[0] == 1:
                    break
            except OSError:
                pass
            time.sleep(0.2)
        for row in common.served(iface.get("parameters")):
            value = plan.params.get(row["name"], common.param_value(robot, row))
            if isinstance(value, dict) and "generated" in value:
                raise SystemExit(f"parameter {row['name']} is generated but the wire plan "
                                 "gives no value for it")
            master.setParam("/rsim", row["name"], value)
        start("rosbridge", ["roslaunch", "--wait", "rosbridge_server",
                            "rosbridge_websocket.launch", f"port:={WIRE_PORT}", "address:=0.0.0.0"])
    else:
        start("rosbridge", ["ros2", "launch", "rosbridge_server",
                            "rosbridge_websocket_launch.xml", f"port:={WIRE_PORT}", "address:=0.0.0.0"])
    for name, cmd in plan.procs:
        start(name, cmd)
    oneshots = [(name, start(name, cmd)) for name, cmd in plan.oneshots]
    if os.environ.get("RSIM_TEST_FAIL_WIRE"):
        # test hook (tests/e2e/test_lifecycle.py): this wire fails during startup
        log("RSIM_TEST_FAIL_WIRE: failing this wire's startup on purpose")
        stop_all()
        return 3

    # Ready once rosbridge answers, the graph holds every recorded node, topic, service and
    # action (all but the optional rows) and every one-shot step has exited with status 0:
    # a controller spawner exits once its controllers are active, so their action servers
    # accept goals. ROS 1 actions are on the graph as their status topics.
    need_nodes = {n["name"] for n in common.served(iface.get("nodes"))}
    need_topics = {t["name"] for t in common.served(iface.get("topics"))}
    need_services = {s["name"] for s in common.served(iface.get("services"))}
    need_actions = {a["name"] for a in common.served(iface.get("actions"))}
    rb = wait_for("127.0.0.1", WIRE_PORT, 120)
    t0 = time.time()
    missing = None
    while time.time() - t0 < 150:
        failed = [f"{name} (status {p.returncode})" for name, p in oneshots
                  if p.poll() not in (None, 0)]
        if failed:
            rb.close()
            log(f"startup step failed: {', '.join(failed)}")
            stop_all()
            return 1
        try:
            nodes = set(rb.call("/rosapi/nodes", timeout=10).get("nodes", []))
            topics = set(rb.call("/rosapi/topics", timeout=10).get("topics", []))
            services = set(rb.call("/rosapi/services", timeout=10).get("services", []))
            if need_actions and dialect == "ros2":
                actions = set(rb.call("/rosapi/action_servers", timeout=10)
                              .get("action_servers", []))
            else:
                actions = {a for a in need_actions if f"{a}/status" in topics}
        except Exception as exc:
            missing = f"rosapi: {exc}"
            time.sleep(1)
            continue
        missing = sorted(need_nodes - nodes) + sorted(need_topics - topics) + \
            sorted(need_services - services) + sorted(need_actions - actions) + \
            [name for name, p in oneshots if p.poll() is None]
        if not missing:
            break
        time.sleep(0.5)
    rb.close()
    if missing:
        log(f"not ready after 150 s; missing: {missing}")
        stop_all()
        return 1
    # ... and every recorded periodic output has delivered its first sample: the wire is
    # ready to provide its required outputs, not only to name them (spec §2.3)
    silent = first_samples(iface, dialect)
    if silent:
        log(f"not ready: no sample yet on {', '.join(silent)}")
        stop_all()
        return 1
    log(f"{READY_MARK} {robot.id}: {len(need_nodes)} nodes, {len(need_topics)} topics, "
        f"{len(need_services)} services, {len(need_actions)} actions")
    # Stay until the simulation removes the robot (the link's on_lost exits the process).
    # A ROS 1 node that dies without unregistering (SIGKILL, a crash) stays on the master
    # and so on rosapi's node list; the wire checks each recorded node answers, and a lost
    # one ends the wire (the spawn reports it and cleans up).
    for _, p in oneshots:
        p._reported = True      # finished, not dead
    last_check = time.time()
    while not stopping.is_set():
        for name, p in procs:
            if p.poll() is not None and not getattr(p, "_reported", False):
                p._reported = True
                log(f"process {name} exited with status {p.returncode}")
        if dialect == "ros1" and time.time() - last_check >= 2.0:
            last_check = time.time()
            lost = ros1_lost_nodes(sorted(need_nodes))
            if lost:
                log(f"lost node(s) {', '.join(lost)}")
                stop_all()
                return 4
        time.sleep(1)
    return 0


#: the least time a periodic output is given to deliver its first sample once the graph is up
FIRST_SAMPLE_S = 30.0


def first_samples(iface: dict, dialect: str) -> list:
    """The served periodic output topics that delivered no message within FIRST_SAMPLE_S
    (or five periods of the slowest, if longer), observed on the graph by
    `first_samples.py`."""
    rows = [t for t in common.served(iface.get("topics"))
            if t.get("direction") == "out" and common.rate_of(t)]
    if not rows:
        return []
    timeout = max(FIRST_SAMPLE_S, 5.0 / min(common.rate_of(t) for t in rows))
    args = [t["name"] if dialect == "ros1" else f"{t['name']}={t['type']}" for t in rows]
    cmd = source_cmd(["python3", "-u", str(HERE / "first_samples.py"), dialect, timeout, *args])
    try:
        res = subprocess.run(cmd, env=ros_env(), stdout=subprocess.PIPE, text=True,
                             timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        return [t["name"] for t in rows]
    lines = [l for l in res.stdout.splitlines() if l.startswith("{")]
    if not lines:
        return [f"(the first-sample probe failed, status {res.returncode})"]
    return json.loads(lines[-1])["silent"]


class _TimeoutTransport(xmlrpc.client.Transport):
    def make_connection(self, host):
        conn = super().make_connection(host)
        conn.timeout = 3.0
        return conn


#: what a late reply raises: socket.timeout is TimeoutError only from Python 3.10 (Noetic's 3.8)
LATE = (TimeoutError, socket.timeout)
MASTER_URI = "http://127.0.0.1:11311"


def ros1_lost_nodes(names) -> list:
    """Recorded nodes that are gone: not registered with the master, or registered but with
    no process behind their XML-RPC server (the connection is refused or reset), twice in a
    row. A reply that is only late -- a busy node, or the whole host stalled, as when the
    simulation ran at a real-time factor of 0.15 for 11 s and a ROSMASTER wire reported its
    live /driver_node lost -- is not a loss; nor is a master that does not answer in time."""
    master = xmlrpc.client.ServerProxy(MASTER_URI, transport=_TimeoutTransport())
    lost = []
    for n in names:
        gone = True
        for _ in range(2):
            try:
                code, _, uri = master.lookupNode("/rsim", n)
                if code == 1:
                    xmlrpc.client.ServerProxy(uri, transport=_TimeoutTransport()).getPid("/rsim")
                    gone = False
                    break
            except LATE:
                gone = False
                break
            except (OSError, xmlrpc.client.Error):
                pass
            time.sleep(0.5)
        if gone:
            lost.append(n)
    return lost


if __name__ == "__main__":
    sys.exit(main())
