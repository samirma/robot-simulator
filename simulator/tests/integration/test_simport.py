"""The simulation process over its control port, without Docker: scene, rendering,
readings, admission, placement refusals, removal on a lost lease, state preservation."""

import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from conftest import SHARED, running_sim, worktop_object_counts

import protocol
import worktop_objects

PORT = 9281
#: the worktop robot of the robot specification
ARM = "rebot_b601_rs"


@pytest.fixture(scope="module")
def sim(logdir):
    with running_sim("molmospaces", "ithor:1", PORT, logdir) as s:
        yield s


def client():
    return protocol.Client("127.0.0.1", PORT)


def wait(pred, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.1)
    return False


def robots(c):
    return {r["id"]: r for r in c.call("robots")["robots"]}


def test_hello_and_scene(sim):
    c = client()
    h = c.call("hello")
    assert h["engine"] == "molmospaces" and h["scene"] == "ithor:1"
    # the worktop is the reference survey's: FloorPlan1's island, top at 1.10 m
    assert abs(h["worktop"]["z"] - 1.10001) < 1e-4 and abs(h["floor_z"]) < 0.01
    assert h["worktop"]["name"].startswith("standardislandheight")
    s = c.call("scene")
    # FloorPlan1's bodies and the six worktop objects' (each its body and the engine model's
    # bodies inside it)
    added = worktop_object_counts("molmospaces")
    assert s["scene_nbody"] == 242 + added["nbody"] and s["nlight"] == 1
    assert len(s["free_bodies"]) > 10
    # the six worktop objects are the scene's own, there with no robot
    assert set(s["staging"]) == {"scene"}
    assert sorted(s["staging"]["scene"]["staged"]) == sorted(worktop_objects.OBJECTS)
    c.close()


def test_rtf_windows_say_which_intervals_ran_in_real_time(sim):
    """Spec §3 Timing: the real-time factor of every completed 10 s window, in wall time,
    for a check to claim no rate or bound for an interval that ran below 0.90."""
    from conftest import real_time_problems

    t0 = time.time()
    problems = real_time_problems(sim.port, t0)        # waits for the window covering now
    c = client()
    res = c.call("rtf", since=t0)
    c.close()
    assert res["window_s"] == 10.0 and res["warn_below"] == 0.9
    assert res["windows"] and all(s < e and e >= t0 for s, e, _ in res["windows"])
    # the window the measurement fell in is judged: one below 0.90 (a loaded host) is
    # reported, never passed over
    covering = [r for s, e, r in res["windows"] if s <= t0 + 0.2]
    assert covering and bool(problems) == any(r < 0.9 for r in covering), (covering, problems)
    assert all("real-time factor" in p and "not claimed" in p for p in problems)


def test_worktop_staging_and_its_removal(sim):
    """The six objects and the cleared loose objects are the scene's, there before a robot
    is; an arm stands among them and, when it goes, nothing of them has changed."""
    c = client()
    s0 = c.call("scene")
    scene = s0["staging"]["scene"]
    names = list(s0["free_bodies"])
    assert sorted(n.split("_")[0] for n in scene["cleared"]) == ["apple", "book", "bread"]
    sunk = c.call("bodies", names=scene["cleared"])["bodies"]
    assert all(b["pos"][2] < -40 for b in sunk.values())     # parked under the scene
    before = c.call("bodies", names=names)["bodies"]
    res = c.call("spawn", robot=ARM, placement="worktop", ports=[])
    c.call("commit")
    assert res["staged"] == scene["staged"] and res["cleared"] == scene["cleared"]
    row = robots(c)[ARM]
    assert row["staged"] == res["staged"] and row["cleared"] == res["cleared"]
    # `scene` names the objects the arm stands among as well (spec §2.3), and the spot
    assert c.call("scene")["staging"][ARM] == {"staged": res["staged"],
                                               "cleared": res["cleared"], "frame": res["frame"]}
    assert res["frame"] == scene["frame"]
    assert np.allclose(res["xyz"][:2], scene["frame"]["xy"])
    assert res["yaw"] == scene["frame"]["yaw"]
    # one body, one wire: no components in any answer
    assert "components" not in res and "components" not in row
    # the arm stands at the scene's objects: they have not moved
    mid = c.call("bodies", names=names)["bodies"]
    for n in names:
        assert np.linalg.norm(np.subtract(mid[n]["pos"], before[n]["pos"])) < 0.02, n
    c.call("remove")
    assert wait(lambda: robots(c) == {})
    after = c.call("bodies", names=names)["bodies"]
    for n in names:
        assert np.linalg.norm(np.subtract(after[n]["pos"], before[n]["pos"])) < 0.02, n
    sc = c.call("scene")
    assert sc["nbody"] == s0["nbody"] and sc["staging"] == s0["staging"]
    assert sorted(sc["free_bodies"]) == sorted(names)
    c.close()


def test_render_png_rgb_depth(sim):
    c = client()
    wt = c.call("hello")["worktop"]
    r = c.call("render", view={"lookat": wt["centroid"] + [wt["z"]], "distance": 2.5,
                               "azimuth": 45, "elevation": -35}, width=320, height=240)
    assert r["_payload"][:8] == b"\x89PNG\r\n\x1a\n"
    r = c.call("render", view={"pos": [0.3, -1.2, 2.0], "target": [-1.6, -1.4, 0.9]},
               width=320, height=240, format="rgb")
    assert len(r["_payload"]) == 320 * 240 * 3
    # straight down onto the open floor from 1 m: the floor is 1 m away
    r = c.call("render", view={"pos": [1.47, 1.52, 1.0], "target": [1.47, 1.5201, 0.0]},
               width=64, height=48, format="depth")
    depth = np.frombuffer(r["_payload"], np.float32).reshape(48, 64)
    assert abs(depth[24, 32] - 1.0) < 0.02
    c.close()


def test_admission_duplicate_busy_and_release(sim):
    a, b = client(), client()
    ra = a.call("spawn", robot="myagv", placement="floor", ports=[9990])
    assert ra["robot"] == "myagv"
    with pytest.raises(protocol.RemoteError, match="another spawn \\(myagv\\) is starting up"):
        b.call("spawn", robot=ARM, placement="worktop", ports=[9991])
    with pytest.raises(protocol.RemoteError, match="another spawn"):
        b.call("precheck", robot=ARM, placement="worktop", ports=[9991])
    a.call("commit")
    with pytest.raises(protocol.RemoteError, match="already spawned"):
        b.call("spawn", robot="myagv", placement="floor", ports=[9992])
    with pytest.raises(protocol.RemoteError, match="port 9990 is reserved"):
        b.call("spawn", robot=ARM, placement="worktop", ports=[9990])
    assert b.call("spawn", robot=ARM, placement="worktop", ports=[9991])["robot"] == ARM
    b.call("commit")
    c = client()
    assert set(robots(c)) == {"myagv", ARM}
    # the worktop is taken: another robot is refused there and nothing is left behind
    with pytest.raises(protocol.RemoteError, match=f"worktop already holds {ARM}"):
        c.call("spawn", robot="ainex", placement="worktop", ports=[9993])
    assert set(robots(c)) == {"myagv", ARM} and c.call("robots")["starting"] is None
    # ending a spawn (its connection) removes its robot and releases its id and port
    a.close()
    assert wait(lambda: "myagv" not in robots(c))
    d = client()
    assert d.call("spawn", robot="myagv", placement="floor", ports=[9990])["robot"] == "myagv"
    d.call("remove")
    b.call("remove")
    assert wait(lambda: robots(c) == {})
    for x in (b, c, d):
        x.close()


def test_a_second_arm_joins_the_worktop_at_a_chosen_place(sim):
    """Spec §2.3 *Chosen place*: two arms on the island, each at its place exactly, moving
    nothing; the refusals; and each one's removal leaves the other where it is."""
    places = {ARM: [-0.52, 0.68, 0.0], "so101": [-0.52, -0.72, 0.0]}
    a, b, c = client(), client(), client()
    free = [n for n in c.call("scene")["free_bodies"]]
    before = c.call("bodies", names=free)["bodies"]
    a.call("spawn", robot=ARM, placement="worktop", ports=[9990], at=places[ARM])
    a.call("commit")
    with pytest.raises(protocol.RemoteError, match="already holds .*only at a chosen place"):
        b.call("precheck", robot="so101", placement="worktop", ports=[9991])
    for at, why in ((places[ARM], f"intersects {ARM}/"), ([5.0, 5.0, 0.0], "stand wholly on"),
                    ([0.0, 0.0], "is \\[x, y, heading\\]")):
        with pytest.raises(protocol.RemoteError, match=why):
            b.call("spawn", robot="so101", placement="worktop", ports=[9991], at=at)
    with pytest.raises(protocol.RemoteError, match="on the worktop only"):
        b.call("spawn", robot="so101", placement="floor", ports=[9991], at=places["so101"])
    with pytest.raises(protocol.RemoteError, match="only an arm"):
        b.call("spawn", robot="myagv", placement="worktop", ports=[9991], at=places["so101"])
    assert set(robots(c)) == {ARM}
    r = b.call("spawn", robot="so101", placement="worktop", ports=[9991], at=places["so101"])
    b.call("commit")
    assert not r["staged"] and not r["cleared"]
    rows = robots(c)
    for rid, at in places.items():
        assert np.allclose([*rows[rid]["xyz"][:2], rows[rid]["yaw"]], at, atol=1e-9), rid
    after = c.call("bodies", names=free)["bodies"]
    moved = {n: float(np.linalg.norm(np.subtract(after[n]["pos"], before[n]["pos"])))
             for n in free}
    assert max(moved.values()) < 1e-3, moved
    a.call("remove")
    assert wait(lambda: set(robots(c)) == {"so101"})
    assert robots(c)["so101"]["xyz"] == rows["so101"]["xyz"]
    b.call("remove")
    assert wait(lambda: robots(c) == {})
    for x in (a, b, c):
        x.close()


def test_unknown_robot_is_refused_with_the_list(sim):
    c = client()
    with pytest.raises(protocol.RemoteError, match="(?s)unknown robot id .foo.*myagv"):
        c.call("spawn", robot="foo", placement="floor", ports=[])
    c.close()


def test_sigkilled_spawn_releases_robot_id_and_placement(sim):
    code = ("import sys, time; sys.path.insert(0, %r); import protocol; "
            "c = protocol.Client('127.0.0.1', %d); c.call('spawn', robot='%s', "
            "placement='worktop', ports=[9994]); c.call('commit'); print('up', flush=True); "
            "time.sleep(600)" % (str(SHARED), PORT, ARM))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "up"
    c = client()
    assert ARM in robots(c)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    assert wait(lambda: ARM not in robots(c))
    # id, port and worktop are free again
    assert c.call("spawn", robot=ARM, placement="worktop", ports=[9994])["robot"] == ARM
    c.call("remove")
    c.close()


def test_readings_ctrl_and_state_preserved_across_spawn_and_removal(sim):
    owner = client()
    res = owner.call("spawn", robot="myagv", placement="floor", ports=[])
    owner.call("commit")
    wire = client()
    desc = wire.call("wire", token=res["token"])["describe"]
    wheels = [a["name"] for a in desc["actuators"] if a["kind"] == "velocity"]
    assert len(wheels) == 4
    wire.call("ctrl", values={w: 5.0 for w in wheels})       # the myAGV drives forward
    time.sleep(1.0)
    r0 = owner.call("readings", robot="myagv")
    other = client()
    other.call("spawn", robot="rosmaster_x3_plus", placement="floor", ports=[])
    other.call("commit")
    r1 = owner.call("readings", robot="myagv")
    # neither time nor the moving robot was reset by the recompile; it keeps its speed
    assert r1["sim_time"] > r0["sim_time"]
    v0 = np.linalg.norm(r0["base"]["linvel_world"][:2])
    v1 = np.linalg.norm(r1["base"]["linvel_world"][:2])
    assert v0 > 0.1 and abs(v1 - v0) < 0.05
    for k in wheels:
        assert abs(r1["ctrl"][k] - 5.0) < 1e-9
    other.call("remove")
    r2 = owner.call("readings", robot="myagv")
    assert r2["sim_time"] > r1["sim_time"]
    assert abs(np.linalg.norm(r2["base"]["linvel_world"][:2]) - v0) < 0.05
    d = np.array(r2["base"]["pos"][:2]) - np.array(r0["base"]["pos"][:2])
    assert np.linalg.norm(d) > 0.05       # it kept driving
    wire.call("ctrl", values={w: 0.0 for w in wheels})
    owner.call("remove")
    for x in (owner, wire, other):
        x.close()


def test_robot_camera_render_matches_its_model_camera(sim):
    c = client()
    c.call("spawn", robot="rosmaster_x3_plus", placement="floor", ports=[])
    c.call("commit")
    r = c.call("render", view={"camera": "rosmaster_x3_plus/camera_color_optical_frame"},
               width=640, height=480, format="rgb")
    img = np.frombuffer(r["_payload"], np.uint8).reshape(480, 640, 3)
    assert img.std() > 1.0
    c.call("remove")
    c.close()


def test_a_wire_ends_a_camera_stream_with_unsubscribe(sim):
    """`unsubscribe` ends a stream (the Astra's lazy pipeline stops rendering with it):
    the ROSMASTER's arm camera `usb_cam` streams its frames, and none come once the stream
    has ended and the frames already in flight are in."""
    owner = client()
    res = owner.call("spawn", robot="rosmaster_x3_plus", placement="floor", ports=[])
    owner.call("commit")
    frames = []
    wire = protocol.Client("127.0.0.1", PORT,
                           on_event=lambda h, p: frames.append(h) if h.get("event") == "sample"
                           else None)
    try:
        wire.call("wire", token=res["token"])
        sid = wire.call("subscribe", stream="camera", rate=10.0, camera="usb_cam", width=640,
                        height=480, rgb=True)["sub"]
        assert wait(lambda: len(frames) >= 3)
        assert all(f["sub"] == sid and (f["width"], f["height"]) == (640, 480) for f in frames)
        wire.call("unsubscribe", sub=sid)
        time.sleep(0.5)                      # the frames in flight
        n = len(frames)
        time.sleep(1.0)
        assert len(frames) == n
        with pytest.raises(protocol.RemoteError, match="no stream"):
            wire.call("unsubscribe", sub=sid)
        # a new stream of the same size renders on the ended one's pool (no new GL contexts
        # to build, which would stall the simulation): its frames come at once
        t0 = time.monotonic()
        sid2 = wire.call("subscribe", stream="camera", rate=10.0, camera="usb_cam", width=640,
                         height=480, rgb=True)["sub"]
        assert wait(lambda: any(f["sub"] == sid2 for f in frames), timeout=2.0)
        assert time.monotonic() - t0 < 2.0
        wire.call("unsubscribe", sub=sid2)
        r = owner.call("render", view={"camera": "rosmaster_x3_plus/usb_cam"}, width=640,
                       height=480, format="rgb")
        assert np.frombuffer(r["_payload"], np.uint8).std() > 1.0
    finally:
        wire.close()
        owner.call("remove")
        owner.close()


def test_readings_and_a_view_framing_the_arm(sim):
    c = client()
    c.call("spawn", robot=ARM, placement="worktop", ports=[])
    c.call("commit")
    rd = c.call("readings", robot=ARM)
    assert set(rd["joints"]) >= {"joint1", "joint6", "gripper_joint1", "gripper_joint2"}
    assert "base_link" in rd["bodies"]
    fr = c.call("render", view={"frame_robot": ARM}, width=320, height=240)
    assert fr["_payload"][:4] == b"\x89PNG"
    c.call("remove")
    c.close()
