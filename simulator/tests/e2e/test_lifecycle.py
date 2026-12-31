"""spawn.sh's lifecycle (spec §2.3, §5 Lifecycle), on MolmoSpaces ithor:1: readiness line and
exit statuses, admission, all-or-nothing startup, cleanup after every kind of end, and
isolation of the robots that stay."""

import os
import shutil
import signal
import subprocess
import threading
import time

import numpy as np
import pytest

from conftest import (REPO, SIM, Spawn, docker_containers, docker_ok, port_free, real_time_problems,
                      running_sim, wait_port_free)

import protocol
import worktop_objects
from rosbridge_client import Rosbridge

SIM_PORT = 9381
#: the worktop robot of the robot specification
ARM = "rebot_b601_rs"
pytestmark = pytest.mark.skipif(not docker_ok(), reason="Docker is not running")


@pytest.fixture(scope="module")
def sim(logdir):
    with running_sim("molmospaces", "ithor:1", SIM_PORT, logdir) as s:
        yield s


def robots(sim_port=SIM_PORT):
    c = protocol.Client("127.0.0.1", sim_port)
    try:
        return {r["id"]: r for r in c.call("robots")["robots"]}
    finally:
        c.close()


def wait(pred, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.3)
    return False


def containers(rid, sim_port=SIM_PORT):
    """The wire containers of a robot in the simulation on `sim_port`."""
    return sorted(set(docker_containers(f"label=rsim.robot={rid}"))
                  & set(docker_containers(f"label=rsim.sim_port={sim_port}")))


def assert_released(rid, ports, sim_port=SIM_PORT):
    assert wait(lambda: rid not in robots(sim_port)), f"{rid} still in the simulation"
    assert wait(lambda: not containers(rid, sim_port)), f"{rid} containers remain"
    for p in ports:
        assert wait_port_free(p, 30), f"port {p} still held"


def test_ready_line_and_sigint_exit_zero(sim, logdir):
    sp = Spawn("myagv", SIM_PORT, 9391, placement="floor", log=logdir / "lc-myagv.log")
    line = sp.wait_ready()
    assert line.startswith("spawn ready: myagv") and "ws://127.0.0.1:9391" in line
    assert "myagv" in robots() and robots()["myagv"]["state"] == "running"
    assert containers("myagv")
    assert sp.stop(signal.SIGINT) == 0
    assert_released("myagv", [9391])


def test_sigterm_exit_zero(sim, logdir):
    sp = Spawn("myagv", SIM_PORT, 9392, placement="floor", log=logdir / "lc-term.log")
    line = sp.wait_ready()
    assert line.startswith("spawn ready: myagv") and "ws://127.0.0.1:9392" in line
    assert sp.stop(signal.SIGTERM) == 0
    assert_released("myagv", [9392])


def test_duplicate_and_busy_refusals_and_isolation(sim, logdir):
    a = Spawn("myagv", SIM_PORT, 9391, placement="floor", log=logdir / "lc-a.log")
    a.wait_ready()
    c = protocol.Client("127.0.0.1", SIM_PORT)
    before = c.call("readings", robot="myagv")
    # a duplicate id is refused, and leaves the running one alone
    dup = Spawn("myagv", SIM_PORT, 9395, placement="floor", log=logdir / "lc-dup.log")
    assert dup.wait_exit(120) != 0
    assert "already spawned" in dup.text()
    assert port_free(9395)
    # a second spawn while another starts up is refused (on the worktop, so that it is
    # refused even if the arm is ready by then)
    b = Spawn(ARM, SIM_PORT, 9396, log=logdir / "lc-b.log")
    assert wait(lambda: "placed on" in b.text() or b.proc.poll() is not None, 300)
    busy = Spawn("ainex", SIM_PORT, 9397, placement="worktop", log=logdir / "lc-busy.log")
    code = busy.wait_exit(120)
    if "spawn ready" not in b.text():
        assert code != 0 and "starting up" in busy.text()
    b.wait_ready()
    # the worktop now holds the arm: another robot is refused there, nothing left behind
    other = Spawn("ainex", SIM_PORT, 9397, placement="worktop", log=logdir / "lc-other.log")
    assert other.wait_exit(120) != 0 and f"worktop already holds {ARM}" in other.text()
    assert "ainex" not in robots() and not containers("ainex")
    # removing the arm does not disturb the myAGV
    assert b.stop() == 0
    assert_released(ARM, [9396])
    after = c.call("readings", robot="myagv")
    assert after["sim_time"] > before["sim_time"]
    moved = sum((x - y) ** 2 for x, y in zip(after["base"]["pos"], before["base"]["pos"])) ** 0.5
    assert moved < 0.01
    c.close()
    assert a.stop() == 0
    assert_released("myagv", [9391])


def test_two_arms_work_side_by_side_in_real_time(sim, logdir):
    """Spec §2.3 *Chosen place*: both arms on the island at their places, each on its own
    wire, move at the same time with every camera streaming, in real time; the first one's
    pose is untouched by the second's arrival and removal."""
    places = {ARM: (-0.52, 0.68, 0), "so101": (-0.52, -0.72, 0)}
    ports = {ARM: 9396, "so101": 9397}
    moves = {ARM: ("/rebotarm/follow_joint_trajectory", [f"joint{i}" for i in range(1, 7)],
                   ([0.3, -0.5, -0.6, 0.3, 0.2, 0.4], [-0.3, -0.2, -0.3, -0.2, -0.2, -0.4])),
             "so101": ("/joint_trajectory_controller/follow_joint_trajectory",
                       ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_flex_joint",
                        "wrist_flex_joint", "wrist_roll_joint"],
                       ([0.4, -0.6, 0.5, 0.4, 0.6], [-0.4, -0.2, 0.0, 0.0, -0.6]))}
    images = {ARM: ["/camera/camera/color/image_raw",
                    "/camera/camera/aligned_depth_to_color/image_raw"], "so101": ["/image_raw"]}
    spawns, bridges, frames, results = {}, {}, {}, {rid: [] for rid in places}
    until = [0.0]

    def move(rid):
        action, names, points = moves[rid]
        rb = Rosbridge("127.0.0.1", ports[rid])
        k = 0
        while time.monotonic() < until[0]:
            res = rb.action(action, "control_msgs/action/FollowJointTrajectory", {"trajectory": {
                "joint_names": names, "points": [{"positions": points[k % 2], "time_from_start":
                                                  {"sec": 2, "nanosec": 0}}]}}, timeout=30)
            results[rid].append(res.get("status"))
            k += 1
        rb.close()
    try:
        for rid, at in places.items():
            spawns[rid] = Spawn(rid, SIM_PORT, ports[rid], at=at, log=logdir / f"lc-2-{rid}.log")
            spawns[rid].wait_ready()
            if rid == ARM:
                stood = robots()[ARM]["xyz"]
        assert robots()[ARM]["xyz"] == stood
        for rid, topics in images.items():
            bridges[rid] = Rosbridge("127.0.0.1", ports[rid])
            for t in topics:
                frames[t] = 0

                def count(_m, t=t):
                    frames[t] += 1
                bridges[rid].subscribe(t, count, compression="cbor")
        time.sleep(2.0)
        t0, n0, seconds = time.time(), dict(frames), 32.0
        until[0] = time.monotonic() + seconds
        threads = [threading.Thread(target=move, args=(rid,)) for rid in places]
        for th in threads:
            th.start()
        time.sleep(seconds)
        rate = {t: (frames[t] - n0[t]) / seconds for t in frames}
        for th in threads:
            th.join(40)
        assert real_time_problems(SIM_PORT, t0) == []
        assert all(r and set(r) == {4} for r in results.values()), results   # all SUCCEEDED
        assert all(abs(r - 30.0) <= 3.0 for r in rate.values()), rate
        assert spawns["so101"].stop() == 0
        assert_released("so101", [ports["so101"]])
        assert robots()[ARM]["xyz"] == stood and spawns[ARM].proc.poll() is None
    finally:
        for rb in bridges.values():
            rb.close()
        for sp in spawns.values():
            sp.stop()
    assert_released(ARM, [ports[ARM]])


def test_worktop_objects_come_and_go_with_the_arm(sim, logdir):
    """The six worktop objects are the scene's, there before spawn.sh starts the arm and after it
    ends, with the island's own loose objects cleared for them throughout."""
    c = protocol.Client("127.0.0.1", SIM_PORT)
    s0 = c.call("scene")
    names = s0["free_bodies"]
    assert {n for n in names if n.startswith("task_")} >= {"task_apple", "task_bowl"}
    before = c.call("bodies", names=names)["bodies"]
    sp = Spawn(ARM, SIM_PORT, 9396, log=logdir / "lc-objects.log")
    sp.wait_ready()
    me = robots()[ARM]
    assert set(me["staged"]) == set(worktop_objects.OBJECTS)
    assert sorted(n.split("_")[0] for n in me["cleared"]) == ["apple", "book", "bread"]
    assert "worktop objects staged" in sp.text()
    sunk = c.call("bodies", names=me["cleared"])["bodies"]
    assert all(b["pos"][2] < -40 for b in sunk.values())
    assert sp.stop() == 0
    assert_released(ARM, [9396])
    sc = c.call("scene")
    assert sc["staging"] == s0["staging"] and sorted(sc["free_bodies"]) == sorted(names)
    after = c.call("bodies", names=names)["bodies"]
    for n in names:
        moved = sum((a - b) ** 2 for a, b in zip(after[n]["pos"], before[n]["pos"])) ** 0.5
        assert moved < 0.005, n
    c.close()


def test_sigkill_releases_robot_containers_ports_and_id(sim, logdir):
    sp = Spawn(ARM, SIM_PORT, 9396, log=logdir / "lc-kill.log")
    sp.wait_ready()
    os.kill(sp.proc.pid, signal.SIGKILL)
    sp.proc.wait()
    assert_released(ARM, [9396])
    again = Spawn(ARM, SIM_PORT, 9396, log=logdir / "lc-kill2.log")
    again.wait_ready()
    assert again.stop() == 0
    assert_released(ARM, [9396])


#: the wire port of the robot that keeps running while another one fails
BYSTANDER_PORT = 9399


@pytest.fixture(scope="class")
def bystander(sim, logdir):
    """The worktop robot, running beside the failures below (spec §5 Lifecycle: isolation
    of existing robots)."""
    sp = Spawn(ARM, SIM_PORT, BYSTANDER_PORT, log=logdir / "lc-bystander.log")
    sp.wait_ready()
    yield sp
    assert sp.stop() == 0
    assert_released(ARM, [BYSTANDER_PORT])


def bystander_state(sp) -> dict:
    """What a failure elsewhere must not change of the running robot: its row, its wire
    container (by id, running), its base pose and joint positions."""
    c = protocol.Client("127.0.0.1", SIM_PORT)
    try:
        rd = c.call("readings", robot=ARM)
    finally:
        c.close()
    (name,) = containers(ARM)
    ids = subprocess.run(["docker", "inspect", "-f", "{{.Id}} {{.State.Running}}", name],
                         stdout=subprocess.PIPE, text=True).stdout.split()
    return {"row": robots()[ARM], "container": (name, *ids), "base": rd["base"],
            "joints": {k: v["position"] for k, v in rd["joints"].items()}}


def assert_undisturbed(sp, before: dict):
    """The bystander is as it was: its spawn still runs, its row, container and pose are
    unchanged, its joints within 0.01 rad of where they were, and its wire still serves."""
    after = bystander_state(sp)
    assert sp.proc.poll() is None, sp.text()[-2000:]
    assert after["row"] == before["row"]
    assert after["container"] == before["container"] and after["container"][-1] == "true"
    for k in ("pos", "quat"):
        assert np.allclose(after["base"][k], before["base"][k], atol=1e-6), k
    moved = {k: abs(after["joints"][k] - v) for k, v in before["joints"].items()}
    assert max(moved.values()) < 0.01, moved
    rb = Rosbridge("127.0.0.1", BYSTANDER_PORT)
    try:
        nodes = set(rb.call("/rosapi/nodes", timeout=30)["nodes"])
    finally:
        rb.close()
    assert {"/reBotArmController", "/robot_state_publisher"} <= nodes, nodes


class TestAFailureLeavesTheOtherRobotsAlone:
    """Every failure of a spawn -- its container exiting, its serving process or a vendor
    node failing, its startup failing part way -- ends that spawn and removes all of it,
    with another robot running beside it that keeps its row, container, wire and state."""

    def test_container_exit_ends_the_spawn(self, sim, bystander, logdir):
        before = bystander_state(bystander)
        sp = Spawn("myagv", SIM_PORT, 9391, placement="floor", log=logdir / "lc-cexit.log")
        sp.wait_ready()
        subprocess.run(["docker", "kill", *containers("myagv")], stdout=subprocess.DEVNULL)
        assert sp.wait_exit(60) != 0
        assert "container exited" in sp.text()
        assert_released("myagv", [9391])
        assert_undisturbed(bystander, before)

    def test_serving_process_failure_ends_the_spawn(self, sim, bystander, logdir):
        before = bystander_state(bystander)
        sp = Spawn("myagv", SIM_PORT, 9391, placement="floor", log=logdir / "lc-proc.log")
        sp.wait_ready()
        (name,) = containers("myagv")
        subprocess.run(["docker", "exec", name, "pkill", "-9", "-f", "rosbridge_websocket"])
        # the container itself keeps running; the spawn notices the wire stopped serving
        assert sp.wait_exit(60) != 0
        assert "stopped serving" in sp.text() or "lost node" in sp.text()
        assert_released("myagv", [9391])
        assert_undisturbed(bystander, before)

    def test_vendor_node_failure_ends_the_spawn(self, sim, bystander, logdir):
        before = bystander_state(bystander)
        sp = Spawn("myagv", SIM_PORT, 9391, placement="floor", log=logdir / "lc-node.log")
        sp.wait_ready()
        (name,) = containers("myagv")
        subprocess.run(["docker", "exec", name, "pkill", "-9", "-f", "robot_pose_ekf"])
        assert sp.wait_exit(60) != 0 and "lost node(s) /robot_pose_ekf" in sp.text()
        assert_released("myagv", [9391])
        assert_undisturbed(bystander, before)

    def test_partially_failed_startup_leaves_nothing(self, sim, bystander, logdir):
        """The robot is added and its wire container started, then the wire fails during
        its startup (the supervisor's test hook): the attempt removes all it created."""
        before = bystander_state(bystander)
        env_before = os.environ.get("RSIM_TEST_FAIL_WIRE")
        os.environ["RSIM_TEST_FAIL_WIRE"] = "1"
        try:
            sp = Spawn("myagv", SIM_PORT, 9392, placement="floor", log=logdir / "lc-partial.log")
        finally:
            if env_before is None:
                del os.environ["RSIM_TEST_FAIL_WIRE"]
            else:
                os.environ["RSIM_TEST_FAIL_WIRE"] = env_before
        assert sp.wait_exit(400) != 0
        assert "failed to start" in sp.text()
        assert_released("myagv", [9392])
        assert "myagv" not in robots()
        c = protocol.Client("127.0.0.1", SIM_PORT)
        assert c.call("robots")["starting"] is None
        c.close()
        assert_undisturbed(bystander, before)


def test_simulation_end_ends_every_spawn_nonzero(logdir):
    with running_sim("molmospaces", "ithor:1", 9382, logdir) as other:
        sp = Spawn("myagv", 9382, 9398, placement="floor", log=logdir / "lc-simend.log")
        sp.wait_ready()
        assert other.stop() == 0
        assert sp.wait_exit(60) != 0
        assert "simulation ended" in sp.text()
        assert wait(lambda: not docker_containers("label=rsim.sim_port=9382"))
        assert wait_port_free(9398, 30)


def test_refusals_without_docker_or_files(sim, tmp_path):
    out = subprocess.run([str(SIM / "spawn.sh"), "myagv", "--sim-port", str(SIM_PORT),
                          "--port", "9391"], env=dict(os.environ, DOCKER_HOST="tcp://127.0.0.1:1"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    assert out.returncode != 0 and "Docker is not running" in out.stdout
    # a robot whose required files are missing is refused, naming run.sh setup
    fake = tmp_path / "repo"
    (fake / "robots_specs").mkdir(parents=True)
    for name in ("high_level_spec.md", "ainex.md"):   # the registry, without the robot's folder
        shutil.copy(REPO / "robots_specs" / name, fake / "robots_specs")
    out = subprocess.run([str(SIM / "spawn.sh"), "ainex", "--sim-port", str(SIM_PORT)],
                         env=dict(os.environ, RSIM_REPO_ROOT=str(fake)), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=120)
    assert out.returncode != 0 and "run.sh setup" in out.stdout
    assert "required files are missing" in out.stdout
    assert "ainex" not in robots()
