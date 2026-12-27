"""A failed spawn attempt cleans up only what it created (spec §2.3 Admission: a failed
attempt releases only its own reservations), with Docker and the simulation stubbed."""

import argparse
import subprocess
import threading

import pytest

import protocol
import spawn


class RefusingSimulation:
    """A simulation that refuses the `spawn` (the id is already another spawn's)."""

    def __init__(self):
        self.closed = threading.Event()
        self.calls = []

    def call(self, op, **fields):
        self.calls.append(op)
        if op == "spawn":
            raise protocol.RemoteError("refused: robot 'rebot_b601_rs' is already spawned in this "
                                       "simulation (running); end that spawn first")
        return {}

    def close(self):
        self.closed.set()


def test_a_refused_attempt_leaves_the_running_spawns_container_alone(monkeypatch):
    """Two spawns of one id both pass their checks; the second is refused by the
    simulation and must not remove the first one's container, which has the same name."""
    docker_calls = []

    def docker(*args, **kw):
        docker_calls.append(list(args))
        return subprocess.CompletedProcess(["docker", *args], 0, "", "")

    monkeypatch.setattr(spawn, "docker", docker)
    monkeypatch.setattr(spawn, "docker_running", lambda: True)
    monkeypatch.setattr(spawn, "port_taken", lambda port: False)
    monkeypatch.setattr(spawn, "ensure_image", lambda robot: "rsim-wire/test:0")
    sp = spawn.Spawn(argparse.Namespace(robot="rebot_b601_rs", placement="worktop", sim_port=9179,
                                        port=9178))
    sp.check()
    sp.client = RefusingSimulation()
    with pytest.raises(spawn.Refusal, match="already spawned"):
        sp.start()
    sp.cleanup()
    assert "spawn" in sp.client.calls
    name = "rsim-9179-rebot_b601_rs-main"
    assert not [c for c in docker_calls if c[:1] in (["rm"], ["run"]) and name in c], docker_calls


# ------------------------------------------------- the foreground watch of a ready wire


class FakeClock:
    """spawn's `time`: it advances only when the watch waits or sleeps."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s


class ClockedDone(threading.Event):
    """`Spawn.done` whose waits advance the clock; the spawn is ended from outside (as by
    Ctrl-C) once `until` seconds have passed."""

    def __init__(self, clock, until):
        super().__init__()
        self.clock, self.until = clock, clock.now + until

    def wait(self, timeout=None):
        self.clock.now += timeout or 0
        if self.clock.now >= self.until:
            self.set()
        return self.is_set()


class Rosapi:
    """A wire's rosbridge whose `/rosapi/nodes` raises `error` for its first `failures` calls,
    then lists the robot's node."""

    def __init__(self, failures, error=None):
        self.closed = threading.Event()
        self.failures, self.calls = failures, 0
        self.error = error or RuntimeError("/rosapi/nodes failed: Service /rosapi/nodes does "
                                           "not exist")

    def call(self, service, args=None, timeout=10.0):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return {"nodes": ["/reBotArmController"]}


def watch(monkeypatch, rb, until, logfile=None):
    clock = FakeClock()
    monkeypatch.setattr(spawn, "time", clock)
    monkeypatch.setattr(spawn, "docker",
                        lambda *args, **kw: subprocess.CompletedProcess(args, 0, "", ""))
    sp = spawn.Spawn(argparse.Namespace(robot="rebot_b601_rs", placement="worktop", sim_port=9179,
                                        port=9178))
    sp.done = ClockedDone(clock, until)
    sp.wire = spawn.Wire(argparse.Namespace(dialect="ros2"), 9178, "rsim-9179-rebot_b601_rs-main")
    sp.wire.required_nodes = ["/reBotArmController"]
    sp.wire.rb = rb
    sp.wire.logfile = logfile
    sp._container_running = lambda name: True
    start = clock.now
    sp.watch()
    return sp, clock.now - start


def test_a_passing_rosapi_error_does_not_end_the_spawn(monkeypatch):
    """rosbridge answers "Service /rosapi/nodes does not exist" when the client it makes for a
    call misses the server for 1 s; a few such answers are not a wire that stopped serving."""
    rb = Rosapi(failures=3)
    sp, _ = watch(monkeypatch, rb, until=60)
    assert (sp.exit_code, sp.reason) == (0, "")
    assert rb.calls > 3


def test_a_lasting_rosapi_error_ends_the_spawn(monkeypatch):
    sp, elapsed = watch(monkeypatch, Rosapi(failures=10**6), until=120)
    assert sp.exit_code == spawn.EXIT_FAILED
    assert "stopped serving (rosapi failing" in sp.reason and "does not exist" in sp.reason
    assert spawn.WIRE_SILENCE <= elapsed < spawn.WIRE_SILENCE + 5


def test_a_closed_rosbridge_ends_the_spawn_at_once(monkeypatch):
    rb = Rosapi(failures=10**6, error=spawn.WebSocketClosed("rosbridge connection closed"))
    sp, elapsed = watch(monkeypatch, rb, until=120)
    assert sp.exit_code == spawn.EXIT_FAILED
    assert "stopped serving (rosbridge: rosbridge connection closed)" in sp.reason
    assert elapsed < 10


#: what the reBot wire's log held when rosapi died of an /rosapi/action_type call (e203)
ROSAPI_DEATH = """\
[rosapi_node-2]     return node.get_action_names_and_types()
[rosapi_node-2]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[rosapi_node-2] AttributeError: 'Rosapi' object has no attribute 'get_action_names_and_types'. Did you mean: 'get_topic_names_and_types'?
[ERROR] [rosapi_node-2]: process has died [pid 89, exit code 1, cmd '/opt/ros/jazzy/lib/rosapi/rosapi_node --ros-args -r __node:=rosapi -r __ns:=/'].
"""


class DeadRosapi:
    """A wire whose rosapi dies at its `dies_at`-th call (its death then in the wire's log)
    while rosbridge goes on answering its own node's services, until its `probe_fails_at`-th
    probe; at its `lost_at`-th probe another process of the wire is reported dead."""

    def __init__(self, logfile, dies_at=3, probe_fails_at=None, lost_at=None):
        self.closed = threading.Event()
        self.logfile, self.dies_at = logfile, dies_at
        self.probe_fails_at, self.lost_at = probe_fails_at, lost_at
        self.calls, self.probes = [], 0

    def call(self, service, args=None, timeout=10.0):
        self.calls.append(service)
        if service.startswith("/rosapi/"):
            if len(self.calls) == self.dies_at:
                with open(self.logfile, "a") as f:
                    f.write(ROSAPI_DEATH)
            if len(self.calls) >= self.dies_at:
                raise RuntimeError(f"{service} failed: Service {service} does not exist")
            return {"nodes": ["/reBotArmController"]}
        assert (service, args) == spawn.ROSBRIDGE_PROBE["ros2"]
        self.probes += 1
        if self.probes == self.lost_at:
            with open(self.logfile, "a") as f:
                f.write("[ERROR] [robot_state_publisher-2]: process has died [pid 90, exit code "
                        "-11, cmd '/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher']."
                        "\n")
        if self.probe_fails_at is not None and self.probes >= self.probe_fails_at:
            raise RuntimeError(f"{service} failed: Service {service} does not exist")
        return {"values": [{"type": 2, "integer_value": 9178}]}


def test_a_dead_rosapi_does_not_end_the_spawn(monkeypatch, tmp_path, capsys):
    """Stock rosapi 2.7.1 on Jazzy dies of any /rosapi/action_type call and is not restarted;
    the robot's interface is still served, so the robot stays, watched through rosbridge."""
    log = tmp_path / "wire.log"
    log.write_text("[wire] RSIM-WIRE-READY rebot_b601_rs: 3 nodes\n")
    rb = DeadRosapi(log)
    sp, _ = watch(monkeypatch, rb, until=300, logfile=log)
    assert (sp.exit_code, sp.reason) == (0, "")
    assert sp.wire.rosapi_died and rb.probes > 100
    err = capsys.readouterr().err
    assert "the wire's rosapi died (AttributeError: 'Rosapi' object has no attribute " \
           "'get_action_names_and_types'" in err and "the robot stays" in err


def test_another_process_lost_after_rosapi_died_ends_the_spawn(monkeypatch, tmp_path):
    log = tmp_path / "wire.log"
    log.write_text("")
    sp, _ = watch(monkeypatch, DeadRosapi(log, lost_at=5), until=300, logfile=log)
    assert sp.exit_code == spawn.EXIT_FAILED
    assert sp.reason == "the wire lost process(es) robot_state_publisher"


def test_a_lasting_rosbridge_error_after_rosapi_died_ends_the_spawn(monkeypatch, tmp_path):
    log = tmp_path / "wire.log"
    log.write_text("")
    sp, elapsed = watch(monkeypatch, DeadRosapi(log, probe_fails_at=5), until=300, logfile=log)
    assert sp.exit_code == spawn.EXIT_FAILED
    assert "stopped serving (rosbridge failing" in sp.reason
    assert elapsed < 4 * 2 + spawn.WIRE_SILENCE + 10


def test_a_failing_rosapi_that_did_not_die_still_ends_the_spawn(monkeypatch, tmp_path):
    """rosapi failing with no death in the wire's log is the wire not serving, as before."""
    log = tmp_path / "wire.log"
    log.write_text("[ERROR] [x]: something else\n")
    sp, elapsed = watch(monkeypatch, Rosapi(failures=10**6), until=120, logfile=log)
    assert "stopped serving (rosapi failing" in sp.reason
    assert spawn.WIRE_SILENCE <= elapsed < spawn.WIRE_SILENCE + 5


def test_a_failed_wires_last_lines_are_shown(tmp_path):
    """A spawn that ends because its wire failed shows what the wire printed last, and where
    the whole log is; one that ends because the simulation did has nothing to show."""
    sp = spawn.Spawn(argparse.Namespace())
    assert sp.last_words() == ""
    sp.wire = spawn.Wire(argparse.Namespace(id="rosmaster_x3_plus", dialect="ros1"), 9178, "x")
    sp.wire.logfile = tmp_path / "x.log"
    sp.wire.logfile.write_text("".join(f"line {i}\n" for i in range(200)) + "Final!!!\n")
    said = sp.last_words()
    assert "Final!!!" in said and str(sp.wire.logfile) in said
    assert "line 199" in said and "line 100\n" not in said
    sp.sim_ended = True
    assert sp.last_words() == ""
