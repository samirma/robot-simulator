"""``teleop.sh``: keyboard teleoperation of a supported mobile robot, cameras shown live.

    teleop.sh [--robot <id>] [--namespace <name>] [--url ws://host:port]

A local pygame window owns keyboard focus. Held/released keys come from SDL key-down and
key-up events (key repeat is disabled and ignored), so a held key is known to be held.

Exit status: 0 ordinary exit (Esc or closing the window); 1 no validated target; 2 refused
(unknown id, arm, namespace override); 3 wire unreachable; 4 connection lost;
5 keyboard input lost; 128+N after a handled signal N (SIGINT 130, SIGTERM 143, SIGHUP 129,
SIGQUIT 131), each of which clears motion intent and attempts the stop first. Any other error
also clears motion intent and attempts the stop first, then propagates (a traceback and
Python's non-zero status).
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Callable, List, Optional

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from robot_console import camera as cam  # noqa: E402
from robot_console.discovery import (  # noqa: E402
    DiscoveryError, SelectionError, fetch_graph, select_target,
)
from robot_console.profiles import (  # noqa: E402
    ProfileError, check_namespace_allowed, refuse_arm, select_id, teleop_ids,
)
from robot_console.rosbridge import DEFAULT_URL, Rosbridge, TransportError, check_url  # noqa: E402
from robot_console.teleop_core import (  # noqa: E402
    ADVERTISE_SETTLE_S, REENABLE_LIMITATION, Sender, TeleopCore, no_delivery_statement,
)

EXIT_OK, EXIT_NO_TARGET, EXIT_REFUSED, EXIT_UNREACHABLE, EXIT_CONN_LOST, EXIT_INPUT_LOST = 0, 1, 2, 3, 4, 5
#: Interruptions the process can handle (console spec §2.1): each ends teleop like an ordinary
#: exit, clearing motion intent and attempting the documented stop.
HANDLED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)

HELP = ("W/S forward/back  A/D strafe  Q/E rotate  Space stop  Enter re-enable  1-9 stop/start camera  "
        "C resume cameras  Esc quit")
#: The keys that stop and start the target's camera streams, the n-th key the n-th stream shown (console spec §2.3:
#: each stream can be stopped and started again). They are not motion keys and never request the stop.
CAMERA_KEYS = 9
HEAD_HELP = "Arrows: head (Left/Right pan, Up/Down tilt)"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="teleop.sh",
        description="Keyboard teleoperation of a supported mobile robot over rosbridge, with its "
                    "cameras shown live. Motion is hold-to-move: releasing the last motion key, "
                    "Space, focus loss, input loss and exit request the robot's documented stop.",
        epilog=f"Teleoperable ids: {', '.join(teleop_ids())}. Keys: {HELP}. AiNex: {HEAD_HELP}. "
               "After validation teleop sends the documented stop once and, if it was delivered, "
               "enables commands at once. A failed stop (at start-up or later) disables commands "
               "until Enter and a fresh key press. If teleop is killed (e.g. SIGKILL) or the connection breaks, no "
               "stop can be sent and stopping is not guaranteed; none of the supported profiles "
               "documents a command watchdog. A lost connection ends teleop (status 4).")
    ap.add_argument("--robot", metavar="ID", help="robot profile (default: identify from the wire)")
    ap.add_argument("--namespace", metavar="NAME",
                    help="only for profiles whose hardware interface documents namespaces")
    ap.add_argument("--url", default=DEFAULT_URL, help=f"rosbridge websocket (default {DEFAULT_URL})")
    return ap


def _wrap(font, text: str, width: int) -> List[str]:
    """``text`` broken at spaces into lines that fit ``width`` pixels in ``font``."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}" if line else word
        if line and font.size(trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def card_notes(spec: cam.StreamSpec) -> List[str]:
    """What a tied stream's card shows under its title, as the page's card does (console spec §2.3): the profile
    camera's caption and, for an infrared stream, how its grey levels are drawn."""
    if not spec.tied:
        return []
    return [t for t in (spec.caption, cam.IR_NOTE if spec.ir else "") if t]


def _key_name(pg, key: int) -> Optional[str]:
    table = {pg.K_w: "w", pg.K_s: "s", pg.K_a: "a", pg.K_d: "d", pg.K_q: "q", pg.K_e: "e",
             pg.K_SPACE: "space", pg.K_RETURN: "enter", pg.K_KP_ENTER: "enter",
             pg.K_ESCAPE: "esc", pg.K_LEFT: "left", pg.K_RIGHT: "right", pg.K_UP: "up",
             pg.K_DOWN: "down"}
    return table.get(key)


class TeleopApp:
    def __init__(self, url: str, profile, namespace: Optional[str],
                 events: Optional[Callable[[], list]] = None, max_seconds: Optional[float] = None,
                 err=sys.stderr) -> None:
        self.url = url
        self.profile = profile
        self.namespace = namespace
        self._events = events
        self.max_seconds = max_seconds
        self.err = err
        self.signal: Optional[int] = None
        self.lost: Optional[str] = None
        self.core: Optional[TeleopCore] = None
        self.target = None
        self.reason = ""
        self.cams: Optional[cam.CameraSet] = None
        self.lines: List[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)
        del self.lines[:-8]
        print(f"teleop: {text}", file=self.err, flush=True)

    # ------------------------------------------------------------ main
    def run(self) -> int:
        for s in HANDLED_SIGNALS:
            signal.signal(s, self._on_signal)
        rb = Rosbridge(self.url)
        try:
            rb.connect(5.0)
        except TransportError as exc:
            self.say(f"wire unreachable: {exc}")
            return EXIT_UNREACHABLE
        rb.on_close(self._on_close)
        import pygame as pg
        self.pg = pg
        pg.display.init()
        pg.font.init()
        self.screen = pg.display.set_mode((1000, 640), pg.RESIZABLE)
        pg.display.set_caption(f"robot console teleop - {self.url}")
        pg.key.set_repeat()           # disabled: only real key-down/key-up events
        self.font = pg.font.Font(None, 20)
        self.big = pg.font.Font(None, 26)
        self.small = pg.font.Font(None, 17)     # a card's caption and infrared note
        code = EXIT_OK
        try:
            code = self._session(rb)
        except TransportError as exc:     # the connection broke while subscribing or advertising
            code = self._connection_lost(self.lost or str(exc))
        except BaseException as exc:      # any other failure ends teleop: stop first, then fail
            self._failed(exc)
            raise
        finally:
            if self.cams:
                self.cams.close()
            rb.close()
            pg.quit()
        return code

    def _on_signal(self, signum, _frame) -> None:
        self.signal = signum

    def _on_close(self, reason: str) -> None:
        self.lost = reason

    def _events_now(self) -> list:
        if self._events is not None:
            return self._events()
        return self.pg.event.get()

    def _session(self, rb: Rosbridge) -> int:
        pg = self.pg
        try:
            graph = fetch_graph(rb)
        except DiscoveryError as exc:
            self.say(f"cannot read the wire: {exc}")
            return EXIT_UNREACHABLE
        self.clock = cam.ClockRef(dialect=graph.dialect)   # the robot's clock, for each frame's age (console spec §2.3)
        self.cams = cam.CameraSet(rb, cam.untied_specs(graph), clock=self.clock)
        try:
            self.target = select_target(graph, self.profile, self.namespace)
        except ProfileError as exc:
            self.say(f"refused: {exc}")
            return EXIT_REFUSED
        except SelectionError as exc:
            self.reason = exc.reason
            self.say(f"no validated target, commands refused: {exc.reason}. Select one explicitly "
                     f"with --robot ({', '.join(teleop_ids())}).")
        if self.target is not None and self.target.profile.is_arm:
            self.say("refused: " + refuse_arm(self.target.profile.id) + " (identified automatically)")
            return EXIT_REFUSED
        if self.target is not None:
            self.cams.close()
            self.cams = cam.CameraSet(rb, cam.target_specs(self.target), present=graph.topics, clock=self.clock)
            self.core = TeleopCore(self.target, Sender(rb), log=self.say)
            for topic, typ in self.core.command_topics():
                rb.advertise(topic, typ)
            self.say(f"target {self.target.label} validated; stop command: "
                     f"{self.target.profile.stop_description()}")
            self.say("if this process is killed (SIGKILL, power loss) or the connection breaks, no "
                     "stop can be sent: " + no_delivery_statement(self.target.profile))
            settle = time.monotonic() + ADVERTISE_SETTLE_S
            while time.monotonic() < settle and self.signal is None and self.lost is None:
                self._pump_display()
                time.sleep(0.02)
            if self.lost is None and self.signal is None:
                if self.core.startup_stop().ok:   # logs its outcome
                    self.core.enable()            # no Enter needed after a delivered stop
                else:
                    self.say("press Enter to enable commands")
        started = time.monotonic()
        clock = pg.time.Clock()
        code = EXIT_OK if self.target is not None else EXIT_NO_TARGET
        end_reason = "exit"
        while True:
            if self.signal is not None:
                code = 128 + int(self.signal)
                end_reason = f"signal {signal.Signals(self.signal).name}"
                break
            if self.lost is not None:
                return self._connection_lost(self.lost)
            if self.max_seconds is not None and time.monotonic() - started > self.max_seconds:
                end_reason = "time limit"
                break
            try:
                events = self._events_now()
            except Exception as exc:  # noqa: BLE001 - the key-event source failed
                if self.core:
                    self.core.input_lost(str(exc))
                else:
                    self.say(f"keyboard input lost: {exc}")
                return EXIT_INPUT_LOST
            if events is None:            # the key-event source ended
                if self.core:
                    self.core.input_lost("event source ended")
                return EXIT_INPUT_LOST
            quit_now = False
            for ev in events:
                if ev.type == pg.QUIT:
                    quit_now, end_reason = True, "window closed"
                elif ev.type == pg.KEYDOWN and ev.key == pg.K_c:
                    if self.cams and self.cams.paused:      # the operator resumes cameras paused on congestion
                        self.cams.resume()
                        self.say("cameras resumed")
                elif ev.type == pg.KEYDOWN and pg.K_1 <= ev.key < pg.K_1 + CAMERA_KEYS:
                    self._toggle_camera(ev.key - pg.K_1)
                elif ev.type == pg.KEYDOWN:
                    k = _key_name(pg, ev.key)
                    if k == "esc":
                        quit_now, end_reason = True, "Esc"
                    elif k and self.core:
                        self.core.key_down(k)
                    elif k:
                        self.say("commands refused: no validated target")
                elif ev.type == pg.KEYUP:
                    k = _key_name(pg, ev.key)
                    if k and self.core:
                        self.core.key_up(k)
                elif ev.type == getattr(pg, "WINDOWFOCUSLOST", -1) or (
                        ev.type == getattr(pg, "ACTIVEEVENT", -2) and getattr(ev, "gain", 1) == 0
                        and getattr(ev, "state", 0) & 2):
                    if self.core:
                        self.core.focus_lost()
            if quit_now:
                break
            if self.core:
                self.core.tick()
            self._pump_display()
            clock.tick(30)
        if self.core:
            out = self.core.shutdown(f"teleop ending ({end_reason})")
            if not out.ok:
                self.say(REENABLE_LIMITATION)
        return code

    def _toggle_camera(self, index: int) -> None:
        """Key ``index + 1``: stop the index-th stream shown, or start it again (CameraSet.toggle)."""
        streams = list(self.cams.streams) if self.cams else []
        if index >= len(streams):
            self.say(f"no camera {index + 1}" + (f" (cameras 1-{len(streams)})" if streams else ""))
            return
        budget = self.target.profile.link_budget_mbps if self.target is not None else None
        self.say(f"camera {index + 1}: {self.cams.toggle(streams[index], budget)}")

    def _failed(self, exc: BaseException) -> None:
        """An unexpected error ends teleop: as on an ordinary exit, clear motion intent and attempt
        the documented stop (console spec §2.1); the error then propagates (non-zero status)."""
        self.say(f"teleop failed: {type(exc).__name__}: {exc}")
        if self.core is None:
            return
        try:
            out = self.core.shutdown(f"teleop ending (error: {type(exc).__name__})")
            if not out.ok:
                self.say(REENABLE_LIMITATION)
        except Exception as stop_exc:  # noqa: BLE001 - report it; the original error propagates
            self.say(f"STOP FAILED (teleop ending after an error): {stop_exc}")

    def _connection_lost(self, reason: str) -> int:
        """Clear intent, show the failure and that no stop can be delivered, end non-zero."""
        if self.core:
            self.core.connection_lost(reason)
        else:
            self.say(f"connection lost ({reason})")
        self.say("teleop ends; relaunch to reconnect")
        self._draw()
        return EXIT_CONN_LOST

    # ------------------------------------------------------------ drawing
    def _pump_display(self) -> None:
        if self.cams:
            was = self.cams.paused
            self.cams.poll()
            if self.cams.paused and not was:
                self.say(f"CAMERAS PAUSED: the link is congested ({self.cams.paused}); press C to resume")
        self._draw()

    def _draw(self) -> None:
        pg = self.pg
        scr = self.screen
        W, H = scr.get_size()
        scr.fill((18, 20, 24))
        streams = list(self.cams.streams.values()) if self.cams else []
        hud_h = 190
        area_h = H - hud_h
        now = time.monotonic()
        if not streams:
            msg = "No cameras" + (" for this robot's profile" if self.target else " discovered on the wire")
            scr.blit(self.big.render(msg, True, (200, 200, 200)), (20, 20))
        else:
            n = len(streams)
            cols = 1 if n == 1 else 2
            rows = (n + cols - 1) // cols
            tw, th = W // cols, area_h // rows
            for i, s in enumerate(streams):
                x, y = (i % cols) * tw, (i // cols) * th
                st = s.state(now)
                notes = [line for text in card_notes(s.spec) for line in _wrap(self.small, text, tw - 16)]
                for k, line in enumerate(notes):           # under the title, above the image
                    scr.blit(self.small.render(line, True, (185, 185, 200)), (x + 8, y + 24 + 15 * k))
                top = 26 + 15 * len(notes)
                ih = max(1, th - top - 4)
                if s.frame is not None and st in (cam.LIVE, cam.LAGGING, cam.UNKNOWN):   # drawn, labelled when not live
                    surf = pg.surfarray.make_surface(s.frame.swapaxes(0, 1))
                    fh, fw = s.frame.shape[:2]
                    scale = min((tw - 8) / fw, ih / fh)
                    surf = pg.transform.smoothscale(surf, (max(1, int(fw * scale)), max(1, int(fh * scale))))
                    scr.blit(surf, (x + 4, y + top))
                else:
                    pg.draw.rect(scr, (40, 40, 44), (x + 4, y + top, tw - 8, ih))
                    txt = s.status_text(now).upper() if st != cam.WAITING else "WAITING FOR FRAMES"
                    scr.blit(self.big.render(txt, True, (240, 160, 60)), (x + 14, y + top + ih // 2))
                colour = (120, 220, 120) if st == cam.LIVE else (240, 160, 60)
                tag = "" if s.spec.tied else "  [not tied to a target]"
                key = f"[{i + 1}] " if s.spec.tied and i < CAMERA_KEYS else ""     # the key that stops/starts it
                scr.blit(self.font.render(f"{key}{s.spec.topic}: {s.status_text(now)}{tag}", True, colour),
                         (x + 6, y + 6))
        y = area_h + 6
        if self.target is not None:
            core = self.core
            if core and not core.connected:
                state = "DISCONNECTED"
            elif core and core.enabled:
                state = "ENABLED"
            elif core and not core.stop_outcomes:
                state = "WAITING for the start-up stop"
            elif core and not core.stop_outcomes[-1].ok:
                state = "DISABLED after a failed stop (Enter re-enables)"
            else:
                state = "DISABLED (press Enter)"
            head = f"{self.target.label} on {self.url}   commands: {state}"
        else:
            head = f"NO VALIDATED TARGET - commands refused: {self.reason}"
        scr.blit(self.big.render(head[:140], True, (255, 255, 255)), (10, y))
        y += 26
        if self.cams and self.cams.paused:          # a warning, never a neutral state
            scr.blit(self.big.render(f"CAMERAS PAUSED - link congested: {self.cams.paused}"[:140] + "  (C resumes)",
                                     True, (255, 140, 60)), (10, y))
            y += 26
        help_line = HELP + ("   " + HEAD_HELP if self.target is not None and self.target.profile.head else "")
        scr.blit(self.font.render(help_line, True, (170, 170, 190)), (10, y))
        y += 22
        if self.core and self.core.held:
            a = self.core.axes()
            scr.blit(self.font.render(f"held {''.join(self.core.held).upper()}  x={a['x']:+.3f} "
                                      f"y={a['y']:+.3f} yaw={a['yaw']:+.3f}", True, (120, 220, 120)), (10, y))
        y += 20
        for line in self.lines[-6:]:
            colour = (255, 110, 110) if ("FAIL" in line or "LOST" in line or "NOT" in line) else (210, 210, 210)
            scr.blit(self.font.render(line[:170], True, colour), (10, y))
            y += 19
        pg.display.flip()


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        check_url(args.url)
        profile = select_id(args.robot, teleop=True)
        if profile is not None:
            check_namespace_allowed(profile, args.namespace)
    except (ProfileError, ValueError) as exc:
        print(f"teleop: refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    return TeleopApp(args.url, profile, args.namespace).run()


if __name__ == "__main__":
    sys.exit(main())
