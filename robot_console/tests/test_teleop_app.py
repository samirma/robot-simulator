"""teleop.sh end to end against the fake rosbridge (console spec §2.1, §2.3, §4).

In-process tests drive the real pygame window (SDL dummy video driver) by posting key and
focus events into SDL's queue; subprocess tests cover signals, connection loss, relaunch and
refusals of the real ``python -m robot_console.teleop`` entry point.
"""

import io
import os
import signal
import subprocess
import sys
import time

import pygame as pg
import pytest

from robot_console.camera import IR_NOTE
from robot_console.profiles import load
from robot_console.rosbridge import Rosbridge, TransportError
from robot_console.teleop import HELP, TeleopApp, card_notes
from wirespec import merge, wire_spec

MOBILE = ["myagv", "ainex", "rosmaster_x3_plus"]
CONSOLE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Script:
    """An event source that posts scheduled events into SDL's queue, then reads it."""

    def __init__(self, steps, fail_at=None, hooks=None):
        self.steps = sorted(steps, key=lambda s: s[0])
        self.n = 0
        self.fail_at = fail_at
        self.hooks = dict(hooks or {})   # step -> callable run when that step is reached
        self.posted = {}          # step -> when its events were posted (time.monotonic)

    def __call__(self):
        self.n += 1
        if self.fail_at is not None and self.n >= self.fail_at:
            raise pg.error("keyboard device went away")
        if self.n in self.hooks:
            self.hooks[self.n]()
        while self.steps and self.steps[0][0] <= self.n:
            step, evs = self.steps.pop(0)
            self.posted[step] = time.monotonic()
            for e in evs:
                pg.event.post(e)
        return pg.event.get()


def down(key):
    return pg.event.Event(pg.KEYDOWN, key=key, mod=0, unicode="", scancode=0)


def up(key):
    return pg.event.Event(pg.KEYUP, key=key, mod=0, unicode="", scancode=0)


def run_app(url, steps, robot=None, fail_at=None, max_seconds=20):
    app = TeleopApp(url, load(robot) if robot else None, None, events=Script(steps, fail_at),
                    max_seconds=max_seconds)
    return app.run(), app


def motion_publishes(srv, p):
    if p.teleop_base:
        return [o["msg"] for o in srv.published(p.teleop_base.topic)]
    return [o["msg"] for o in srv.published(p.teleop_walk.param_topic)]


def stop_ops(srv, p):
    if p.teleop_walk:
        return [c for c in srv.calls("/walking/command") if c["args"] == {"command": "stop"}]
    return [o for o in srv.published(p.stop[0].name) if o["msg"] == p.stop[0].msg]


@pytest.mark.parametrize("pid", MOBILE)
def test_hold_release_and_exit_through_the_window(fake, pid):
    p = load(pid)
    srv = fake(wire_spec(p))
    # no Enter: commands are enabled once the start-up stop was delivered
    steps = [(10, [down(pg.K_w)]), (11, [down(pg.K_w)]),   # a repeated key-down is not a fresh press
             (25, [up(pg.K_w)]),
             (30, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps)
    assert code == 0
    moves = motion_publishes(srv, p)
    sx = (p.teleop_base or p.teleop_walk).axes["x"].speed
    field = "linear" if p.teleop_base else None
    xs = [m["linear"]["x"] if field else m[p.teleop_walk.axes["x"].field] for m in moves]
    assert sx in xs and all(abs(x) <= (p.teleop_base or p.teleop_walk).axes["x"].limit for x in xs)
    # start-up stop, release stop and exit stop, in that order
    assert len(stop_ops(srv, p)) >= 3
    first_move = min(o["_t"] for o in srv.command_ops() if o.get("op") == "publish"
                     and o["topic"] == (p.teleop_base.topic if p.teleop_base else p.teleop_walk.param_topic)
                     and o["msg"] != (p.stop[0].msg if p.teleop_base else None))
    first_stop = min(o["_t"] for o in stop_ops(srv, p))
    assert first_stop < first_move, "the start-up stop precedes any motion"


def stops_between(srv, p, script, a, b):
    """Stop ops the bridge received after step ``a``'s events were posted, before step ``b``'s."""
    return [o for o in stop_ops(srv, p) if script.posted[a] <= o["_t"] < script.posted[b]]


@pytest.mark.parametrize("pid", ["myagv", "ainex"])
def test_focus_loss_stops(fake, pid):
    p = load(pid)
    srv = fake(wire_spec(p))
    steps = [(3, [down(pg.K_RETURN), up(pg.K_RETURN)]), (5, [down(pg.K_q)]),
             (12, [pg.event.Event(pg.WINDOWFOCUSLOST)]), (20, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps)
    assert code == 0
    assert any("lost keyboard focus" in m for m in app.core.messages + app.lines)
    assert len(stops_between(srv, p, app._events, 12, 20)) == 1, "focus loss reached the wire as a stop"


def test_focus_loss_requests_stop_while_commands_are_disabled(fake):
    """After a failed start-up stop commands stay disabled, and focus loss still requests stop."""
    p = load("ainex")
    srv = fake(wire_spec(p))
    srv.set_service("/walking/command", "fail")
    steps = [(10, [pg.event.Event(pg.WINDOWFOCUSLOST)]), (20, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps, robot="ainex")
    assert code == 0 and not app.core.enabled
    assert any("STOP FAILED (start-up" in m for m in app.core.messages + app.lines)
    assert len(stops_between(srv, p, app._events, 10, 20)) == 1
    assert len(stop_ops(srv, p)) == 3, "start-up, focus loss and exit each requested the stop"


def test_enter_reenables_after_a_failed_startup_stop_with_fresh_input(fake):
    """Console spec §2.1: a failed start-up stop leaves commands disabled (keys are ignored and
    the limitation is shown); Enter re-enables them without checking that the robot stopped, and
    only a fresh key press moves the robot."""
    p = load("ainex")
    srv = fake(wire_spec(p))
    refused = []

    def walking_command(args):                    # the first stop (the start-up stop) is refused
        if args.get("command") == "stop" and not refused:
            refused.append(args)
            raise RuntimeError("stop refused")
        return {"result": True}
    srv.set_service("/walking/command", walking_command)
    steps = [(10, [down(pg.K_w)]), (14, [down(pg.K_RETURN), up(pg.K_RETURN)]),
             (20, [up(pg.K_w)]), (24, [down(pg.K_w)]), (34, [up(pg.K_w)]), (40, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps, robot="ainex")
    assert code == 0 and refused
    text = app.core.messages + app.lines
    assert any("STOP FAILED (start-up" in m and "does not check or confirm" in m for m in text), text
    script = app._events
    moves = [o for o in srv.published(p.teleop_walk.param_topic)]
    assert moves and min(o["_t"] for o in moves) >= script.posted[24], "no motion before Enter and a fresh press"
    starts = [c for c in srv.calls("/walking/command") if c["args"] == {"command": "start"}]
    assert len(starts) == 1 and starts[0]["_t"] >= script.posted[24]
    assert len(stop_ops(srv, p)) == 3, "start-up (refused), release and exit"


def test_cameras_show_live_then_stale_in_the_window(fake):
    """Console spec §2.3 in teleop: the profile camera is live while frames arrive and turns stale
    (its frame no longer drawn as live) once they stop."""
    p = load("myagv")
    srv = fake(wire_spec(p, include_optional=True))         # with the camera boot
    topic = p.cameras[0].topic
    seen = {}
    script = Script([(90, [down(pg.K_ESCAPE)])])
    app = TeleopApp(srv.url, None, None, events=script, max_seconds=30)

    def look(step):
        s = app.cams.streams[topic]
        seen[step] = (s.state(), s.status_text(), s.spec.tied)
    script.hooks = {40: lambda: look(40), 41: lambda: srv.paused.add(topic), 89: lambda: look(89)}
    assert app.run() == 0
    assert seen[40][0] == "live" and seen[40][2], seen
    assert seen[89][0] == "stale" and seen[89][1].startswith("stale: last frame"), seen


def test_x3_teleop_streams_every_camera_at_its_rate_cap(fake):
    """teleop.sh on the ROSMASTER: once the target is validated every profile camera is subscribed and live, each at
    its profile cap (2 frames/s, the USB JPEG 5) with queue_length 1."""
    p = load("rosmaster_x3_plus")
    srv = fake(wire_spec(p, include_optional=True))
    seen, subs = {}, {}
    script = Script([(40, [down(pg.K_ESCAPE)])])
    app = TeleopApp(srv.url, p, None, events=script, max_seconds=30)

    def look():
        seen.update({t: (s.state(), s.status_text()) for t, s in app.cams.streams.items()})
        subs.update({sid: t for c in srv.clients if not c.closed for sid, t in c.subs.items()})
    script.hooks = {35: look}
    assert app.run() == 0
    assert {t: v[0] for t, v in seen.items() if t in {c.topic for c in p.cameras}} == {c.topic: "live" for c in p.cameras}, seen
    assert set(subs.values()) & {c.topic for c in p.cameras} == {c.topic for c in p.cameras}
    tied = [o for o in srv.ops_of("subscribe") if o["id"] in subs and o["topic"] in {c.topic for c in p.cameras}]
    assert sorted((o["topic"], o["throttle_rate"], o["queue_length"]) for o in tied) == sorted(
        (c.topic, c.throttle_ms(), 1) for c in p.cameras)


class FontRecorder:
    """Stands in for a pygame font: renders through it and records every text drawn with it."""

    def __init__(self, font):
        self.font, self.texts, self.widths = font, [], []

    def render(self, text, *args):
        self.texts.append(text)
        self.widths.append(self.font.size(text)[0])
        return self.font.render(text, *args)

    def size(self, text):
        return self.font.size(text)


@pytest.mark.parametrize("pid", ["rosmaster_x3_plus", "ainex"])
def test_camera_cards_show_their_caption_and_the_infrared_note(fake, pid):
    """Console spec §2.3 in teleop (both entry points): a camera's caption is shown on its card, and an infrared
    camera's card says how its grey levels are drawn, as the page's card does: the ROSMASTER's depth and infrared
    captions and its infrared note, the AiNex's rectified stream's caption. Each note is wrapped to its tile."""
    p = load(pid)
    srv = fake(wire_spec(p, include_optional=True))
    rec = {}
    script = Script([(30, [down(pg.K_ESCAPE)])])
    app = TeleopApp(srv.url, p, None, events=script, max_seconds=30)

    def record():
        rec["font"] = app.small = FontRecorder(app.small)
    script.hooks = {20: record}
    assert app.run() == 0
    texts = rec["font"].texts
    drawn = " ".join(texts)
    captioned = {c.topic: c.caption for c in p.cameras if c.caption}
    want = {"rosmaster_x3_plus": {"/camera/depth/image_raw", "/camera/ir/image_raw"},
            "ainex": {"/camera/image_rect_color"}}[pid]
    assert want <= set(captioned), captioned
    for topic, caption in captioned.items():
        assert caption in drawn, (topic, caption)
    streams = app.cams.streams
    for c in p.cameras:
        notes = card_notes(streams[c.topic].spec)
        assert notes == [x for x in (c.caption, IR_NOTE if c.kind == "ir" else "") if x], (c.topic, notes)
    irs = [c for c in p.cameras if c.kind == "ir"]
    assert [c.topic for c in irs] == (["/camera/ir/image_raw"] if pid == "rosmaster_x3_plus" else [])
    assert (IR_NOTE in drawn) == bool(irs)
    assert IR_NOTE in open(os.path.join(CONSOLE, "src", "robot_console", "web", "console.js")).read()   # the page's
    tile = 1000 // (1 if len(streams) == 1 else 2) - 16
    assert texts and max(rec["font"].widths) <= tile


def test_each_camera_is_stopped_and_started_again_with_its_key(fake):
    """Console spec §2.3, §4 in teleop: every camera is on without a key; key n stops the n-th stream shown (its tile
    is labelled [n]): it is unsubscribed and OFF, its age no longer shown; the same key starts it again at its cap.
    The camera keys are not motion keys: they send nothing to the robot."""
    p = load("rosmaster_x3_plus")
    srv = fake(wire_spec(p, include_optional=True))
    depth = p.cameras[1]                                     # the second stream shown: key 2
    seen = {}
    script = Script([(36, [down(pg.K_2), up(pg.K_2)]), (61, [down(pg.K_2), up(pg.K_2)]), (130, [down(pg.K_ESCAPE)])])
    log = io.StringIO()
    app = TeleopApp(srv.url, p, None, events=script, max_seconds=30, err=log)

    def look(step):
        seen[step] = {t: (s.state(), s.status_text(), s.sid) for t, s in app.cams.streams.items()}
    script.hooks = {35: lambda: look(35), 60: lambda: look(60), 129: lambda: look(129)}
    assert app.run() == 0
    assert list(app.cams.streams)[1] == depth.topic
    assert seen[35][depth.topic][0] == "live", seen[35]
    state, text, sid = seen[60][depth.topic]
    assert (state, sid) == ("off", None) and text.startswith("off: stopped by the operator") and " old" not in text
    assert all(seen[60][c.topic][0] == "live" for c in p.cameras if c is not depth), seen[60]
    assert seen[129][depth.topic][0] == "live", seen[129]
    subs = [o for o in srv.ops_of("subscribe") if o["topic"] == depth.topic]
    assert [(o["throttle_rate"], o["queue_length"]) for o in subs] == [(depth.throttle_ms(), 1)] * 2
    assert subs[0]["id"] in {o["id"] for o in srv.ops_of("unsubscribe")}
    out = log.getvalue()
    assert f"teleop: camera 2: {depth.topic}: stopped\n" in out and f"teleop: camera 2: {depth.topic}: started\n" in out
    assert not [m for m in motion_publishes(srv, p) if m != p.stop[0].msg]      # no motion: only stops were sent
    assert "1-9 stop/start camera" in HELP


def test_input_loss_stops_and_exits_nonzero(fake):
    p = load("myagv")
    srv = fake(wire_spec(p))
    steps = [(3, [down(pg.K_RETURN), up(pg.K_RETURN)]), (5, [down(pg.K_w)])]
    code, app = run_app(srv.url, steps, fail_at=15)
    assert code == 5
    assert srv.published("/cmd_vel")[-1]["msg"] == p.stop[0].msg


def test_unexpected_error_attempts_the_stop_then_propagates(fake):
    """Console spec §2.1: an exit the process can handle clears motion intent and attempts the
    documented stop. An unexpected error (here the window failing to draw while W is held) does
    so before the error propagates out of teleop (a non-zero status)."""
    p = load("myagv")
    srv = fake(wire_spec(p))
    failed_at = []

    def broken_draw():
        raise RuntimeError("draw failed")

    def break_window():
        failed_at.append(time.monotonic())
        app._draw = broken_draw
    script = Script([(5, [down(pg.K_w)])], hooks={20: break_window})
    app = TeleopApp(srv.url, None, None, events=script, max_seconds=20)
    with pytest.raises(RuntimeError, match="draw failed"):
        app.run()
    moves = [o for o in srv.published("/cmd_vel") if o["msg"] != p.stop[0].msg]
    assert moves and min(o["_t"] for o in moves) < failed_at[0], "W was held when the error came"
    assert [o for o in stop_ops(srv, p) if o["_t"] > failed_at[0]], "the stop was attempted after the error"
    assert srv.published("/cmd_vel")[-1]["msg"] == p.stop[0].msg
    assert not app.core.enabled and not app.core.held
    assert any("teleop ending (error: RuntimeError)" in m for m in app.core.messages + app.lines)


def test_ainex_head_arrows(fake):
    p = load("ainex")
    srv = fake(wire_spec(p))
    srv.set_service("/ros_robot_controller/bus_servo/get_position",     # head at 500 pulses = 0 rad
                    lambda args: {"success": True, "position": [{"id": i, "position": 500} for i in args["id"]]})
    steps = [(3, [down(pg.K_RETURN), up(pg.K_RETURN)]), (5, [down(pg.K_LEFT)]), (40, [up(pg.K_LEFT)]),
             (45, [down(pg.K_UP)]), (60, [up(pg.K_UP)]), (65, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps, robot="ainex")
    assert code == 0
    pans = [o["msg"]["position"] for o in srv.published("/head_pan_controller/command")]
    tilts = [o["msg"]["position"] for o in srv.published("/head_tilt_controller/command")]
    # Left turns the head to the robot's left: a positive pan, the vendor app's 'left'
    # (app_node.py#L143-L150, #L709-L715), a negative head_pan on the vendor model's -Z axis
    # (ainex.urdf.xacro#L786-L787; console spec §2.1)
    assert pans and pans == sorted(pans) and max(pans) <= p.head["pan"].max
    assert max(pans) > 0.5
    assert tilts and max(tilts) <= p.head["tilt"].max
    # head keys never request the walking stop; only start-up and exit did
    assert len(stop_ops(srv, p)) == 2


def test_connection_lost_while_advertising_ends_with_status_4(fake, monkeypatch):
    """The socket drops after discovery, before the start-up stop: no traceback, status 4."""
    p = load("myagv")
    srv = fake(wire_spec(p))

    def advertise(self, topic, type):        # the socket drops as teleop advertises
        srv.drop_all()
        raise TransportError("send failed")
    monkeypatch.setattr(Rosbridge, "advertise", advertise)
    code, app = run_app(srv.url, [(30, [down(pg.K_ESCAPE)])])
    assert code == 4
    assert any("NOT guaranteed" in line for line in app.lines), app.lines
    assert app.lines[-1] == "teleop ends; relaunch to reconnect"
    assert stop_ops(srv, p) == [], "no stop is claimed or sent"


def test_launcher_header_describes_automatic_enable():
    """teleop.sh's header follows console spec §2.1."""
    with open(os.path.join(CONSOLE, "teleop.sh")) as f:
        text = f.read()
    assert "Enter enable commands" not in text and "re-enable" in text


@pytest.mark.parametrize("pid", ["rebot_b601_rs", "so101"])
def test_automatically_identified_arm_is_refused(fake, pid):
    srv = fake(wire_spec(load(pid)))
    code, app = run_app(srv.url, [(2, [down(pg.K_ESCAPE)])])
    assert code == 2
    assert any("myagv, ainex, rosmaster_x3_plus" in line for line in app.lines)
    assert srv.command_ops() == []


def test_no_target_refuses_commands_and_shows_untied_cameras(fake):
    srv = fake(merge(wire_spec(load("myagv"), include_optional=True), wire_spec(load("rosmaster_x3_plus"))))
    steps = [(2, [down(pg.K_RETURN), down(pg.K_w)]), (15, [down(pg.K_ESCAPE)])]
    code, app = run_app(srv.url, steps)
    assert code == 1
    assert "myagv" in app.reason and "rosmaster_x3_plus" in app.reason
    streams = list(app.cams.streams.values())
    assert [s.spec.topic for s in streams] == ["/camera/depth/image_raw", "/camera/ir/image_raw",
                                               "/camera/rgb/image_raw", "/usb_cam/image_raw"]
    assert not any(s.spec.tied for s in streams)
    # untied streams are previews started only on request (no profile says what they cost): none is subscribed
    assert not {o["topic"] for o in srv.ops_of("subscribe")} & {s.spec.topic for s in streams}
    assert {s.state() for s in streams} == {"off"} and all(s.spec.throttle_ms == 500 for s in streams)
    assert srv.command_ops() == []


# ------------------------------------------------------------------ subprocess

def launch(url, *args):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy")
    return subprocess.Popen([sys.executable, "-m", "robot_console.teleop", "--url", url, *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def wait_for(pred, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("sig, code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
@pytest.mark.parametrize("pid", MOBILE)
def test_handled_signals_stop_and_exit(fake, pid, sig, code):
    p = load(pid)
    srv = fake(wire_spec(p))
    proc = launch(srv.url)
    assert wait_for(lambda: len(stop_ops(srv, p)) >= 1), "start-up stop after validation"
    time.sleep(0.3)
    proc.send_signal(sig)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == code, out
    assert len(stop_ops(srv, p)) == 2, out
    assert motion_publishes(srv, p) == [o["msg"] for o in stop_ops(srv, p)] if p.teleop_base else True


@pytest.mark.parametrize("sig, code", [(signal.SIGHUP, 129), (signal.SIGQUIT, 131)])
def test_other_handled_interruptions_stop_and_exit(fake, sig, code):
    """A closed terminal (SIGHUP) or Ctrl-\\ (SIGQUIT) is an interruption the process can handle
    (console spec §2.1): it clears intent and attempts the stop like SIGINT/SIGTERM."""
    p = load("myagv")
    srv = fake(wire_spec(p))
    proc = launch(srv.url)
    assert wait_for(lambda: len(stop_ops(srv, p)) >= 1)
    time.sleep(0.3)
    proc.send_signal(sig)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == code, out
    assert len(stop_ops(srv, p)) == 2, out


@pytest.mark.parametrize("pid", MOBILE)
def test_connection_loss_ends_teleop_nonzero_without_claiming_a_stop(fake, pid):
    p = load(pid)
    srv = fake(wire_spec(p))
    proc = launch(srv.url)
    assert wait_for(lambda: len(stop_ops(srv, p)) >= 1)
    srv.drop_all()
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 4, out
    assert "CONNECTION LOST" in out and "NOT guaranteed" in out
    assert "stop requested (teleop ending" not in out


def test_every_start_stops_once_without_resumed_motion(fake):
    p = load("rosmaster_x3_plus")
    srv = fake(wire_spec(p))
    for n in (1, 2):
        proc = launch(srv.url)
        assert wait_for(lambda: len(stop_ops(srv, p)) >= 2 * n - 1)
        time.sleep(0.5)
        assert all(m == p.stop[0].msg for m in motion_publishes(srv, p)), "no resumed motion"
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=20)
    assert len(stop_ops(srv, p)) == 4


@pytest.mark.parametrize("args, word", [
    (["--robot", "turtlebot"], "unknown robot id"),
    (["--robot", "so100"], "unknown robot id"),
    (["--robot", "rebot_b601_rs"], "is an arm"),
    (["--robot", "so101"], "is an arm"),
    (["--robot", "myagv", "--namespace", "robot1"], "no namespace override"),
])
def test_refusals(args, word):
    proc = launch("ws://127.0.0.1:1", *args)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 2 and word in out, out
    if "arm" in word:
        assert "myagv, ainex, rosmaster_x3_plus" in out


def test_unreachable():
    proc = launch("ws://127.0.0.1:1")
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 3 and "unreachable" in out
