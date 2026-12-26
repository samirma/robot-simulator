"""The AiNex controller board, simulated: a drop-in for the vendor's
`ros_robot_controller.ros_robot_controller_sdk` (its `Board` class), injected by
`run_with_fakes.py` so the vendor's ros_robot_controller_node runs unchanged.

Where the real SDK exchanges packets with the STM32 board over /dev/rrc, this one talks
to the simulation:

* bus servos 1-24 (Hiwonder serial servos, 0-1000 pulses over 240 deg): a servo moves to
  its pulse linearly over the commanded move time, or at its top speed (0.2 s per 60 deg,
  the figure ainex_controller itself uses, over elapsed wall time) for a move time of 0;
  each drives the position actuator of its joint. Servo id -> joint and pulse <-> radian
  come from the controller's
  own `servo_controller.yaml` (the /ainex_controller/controllers parameter): the
  controller's angle = (pulse - init) / (+-1000 / 240 deg), the sign flipped where
  min > max, and the joint's URDF angle is that times the joint's direction in the record
  (ros.yml model.joint_directions: the horn turns against the URDF axis on some joints).
  Position reads return the simulated joint in pulses, unpowered too.
* each servo keeps what the SDK writes to it, packed as the SDK packs it (struct.error, and
  nothing sent, for a value its packet cannot hold): its id (set_id re-addresses it: the
  servo then answers to the new id only, and two servos given one id both obey it -- a
  read of a shared id, or of one no servo has, gets no answer, None; a command to 254, the
  bus's broadcast id, reaches every servo, and a read of it, with more than one servo on the
  bus, gets None), offset (saved by save_offset; it moves nothing: what an offset does to
  the horn is in no pinned source),
  angle limit (a target outside it stops at it, as one outside 0-1000 stops at the working
  range), voltage and temperature limits (stored and read back; the simulated battery and
  temperature never reach them). Torque off unpowers the servo's actuator in the
  simulation (the control port's `power`): it applies no force and the joint moves only as
  the physics moves it, limp; torque on powers it again holding where the joint is then
  (which target a re-powered servo takes is in no pinned source). Before anything is
  written a servo reads back voltage limit 4500-14500, temperature limit 85 and angle limit
  0-1000 (the values the SDK self-test writes, ros_robot_controller_sdk.py#L571-L578),
  offset 0 and temperature 35 (a servo at room temperature) -- estimates.
* the IMU reports from the IMU site at 200 Hz (estimate: the firmware's report rate is in
  no pinned source; the record takes the node's 100 Hz loop cap as the published rate, so
  the board reports faster than the loop polls and every cycle finds the newest sample):
  acceleration in g, the raw reading of the robot's accelerometer as Hiwonder measured it
  (ros.yml sensors.imus[].accel_calibration, imu_calib.yaml: /imu_corrected = SM raw - bias in
  m/s^2, so the unit reads raw = SM^-1 (a + bias) for the simulated acceleration a, not a
  itself; a reading of a made /imu_corrected 9.63 m/s^2 at rest, which the calibrated unit
  never reads), rates in deg/s (the turn of the IMU site since the sample the node last
  took, over the simulated time between them, times the pace of the simulation: a real gyro
  integrates between reads, and the node integrates its rates over wall time; an instantaneous
  rate sampled from a walking body's impacts lost or added up to 10 deg in a 0.25 m step), and
  the magnetometer in its raw unit, microtesla
  (ros.yml mag_raw): a fixed local field B (estimate, common.MAG_FIELD_WORLD) in imu_link,
  as the raw reading the vendor's calibration (the /ros_robot_controller/calibration matrix
  of mag_calib.yaml, mag = A raw + b) maps to it, raw = A^-1 (B - b), so /mag is B in
  tesla; battery 11.1 V as millivolts every second (estimate: the pack is not simulated).
  No gamepad receiver, SBUS or button events.
* the board's outputs the simulation does not reproduce -- buzzer, LEDs, RGB, OLED, the DC
  motor and PWM servo ports, none of which the AiNex's joints use -- take their commands and
  do nothing (`Outputs`). A second process that opens the board for those alone, as
  joystick_control.py does for its buzzer, gets `Outputs` itself (`ainex_board_outputs.py`):
  it needs no link to the simulation and drives no servo.
"""

from __future__ import annotations

import math
import queue
import struct
import sys
import threading
import time
from pathlib import Path

_WIRE = Path(__file__).resolve().parents[2]
for _p in (str(_WIRE), str(_WIRE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import numpy as np  # noqa: E402


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def turn_between(q0, q1):
    """The rotation vector (rad, in the frame of q0) that turns orientation q0 (w, x, y, z) into
    q1: what a gyro integrates between two reads."""
    Rr = _R(q0).T @ _R(q1)
    ang = math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))
    v = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    return v / 2 if ang < 1e-6 else v * ang / (2 * math.sin(ang))

TICKS_PER_RAD = 180 / 3.1415926 / 240 * 1000     # ainex_controller's ENCODER_TICKS_PER_RADIAN
SERVO_SPEED = math.radians(60) / 0.2               # rad/s: 0.2 s per 60 deg
RATE = 200.0
GRAVITY = 9.80665
PACE_WINDOW = 1.0          # s of wall time over which the simulation's pace is measured
IMU_REPORT_HZ = 200.0     # estimate, faster than the node's 100 Hz loop (module docstring)
#: the SDK's pause after each servo configuration write (ros_robot_controller_sdk.py#L395-L431)
CONFIG_WRITE_S = 0.02
SERVO_RANGE = (0, 1000)   # pulses: the servo's working range
#: the bus's broadcast id: a command to it reaches every servo (ros_robot_controller_sdk.py
#: #L465-L466, #L561-L565; ros.yml bus_servo/set_position position[].id)
BROADCAST_ID = 254
#: what a servo reads back before anything is written to it (estimates, module docstring)
SERVO_TEMP = 35
SERVO_CONFIG = {"offset": 0, "angle_limit": SERVO_RANGE, "vin_limit": (4500, 14500),
                "temp_limit": 85}
#: the local field the magnetometer reads, in tesla (common.MAG_FIELD_WORLD is in gauss)
MAG_FIELD_T = tuple(1e-4 * g for g in common.MAG_FIELD_WORLD)
#: the vendor's magnetometer calibration (mag_calib.yaml): mag = A raw + b, a 4x4 matrix
CALIBRATION = "/ros_robot_controller/calibration"


def joint_directions(iface: dict) -> dict:
    """{joint: +-1}: URDF angle = direction x the controller's angle (ros.yml
    model.joint_directions; a joint it does not list turns with the URDF axis)."""
    return {j: int(r["direction"]) for r in (iface.get("model") or {}).get("joint_directions") or []
            for j in r.get("joints") or []}


class Outputs:
    """The board's outputs the simulation does not reproduce: each takes its command and
    does nothing (no sound, light or display is simulated, and nothing of the AiNex hangs on
    the DC motor or PWM servo ports)."""

    def __init__(self, device="/dev/rrc", baudrate=1000000, timeout=5):
        pass

    def set_led(self, *a, **k):
        pass

    def set_buzzer(self, *a, **k):
        pass

    def set_motor_speed(self, *a, **k):
        pass

    def set_oled_text(self, *a, **k):
        pass

    def set_rgb(self, *a, **k):
        pass

    def set_motor_duty(self, *a, **k):
        pass

    def pwm_servo_set_position(self, *a, **k):
        pass

    def pwm_servo_set_offset(self, *a, **k):
        pass


class Board(Outputs):
    def __init__(self, device="/dev/rrc", baudrate=1000000, timeout=5):
        import rospy

        self.enable_recv = False
        ctl = rospy.get_param("/ainex_controller/controllers", {})
        iface = common.interface()
        directions = joint_directions(iface)
        # Each servo by its key, the id servo_controller.yaml gives it: (joint, init pulse,
        # ticks per URDF rad with sign), and what it keeps -- the id it answers to now, its
        # torque, and the configuration the SDK writes (module docstring).
        self.joint = {}
        self.servo = {}
        for c in ctl.values():
            if c.get("type") != "JointPositionController":
                continue
            s = c["servo"]
            sign = -1.0 if s["min"] > s["max"] else 1.0
            k = sign * TICKS_PER_RAD * directions.get(c["joint_name"], 1)
            self.joint[int(s["id"])] = (c["joint_name"], float(s["init"]), k)
            self.servo[int(s["id"])] = dict(SERVO_CONFIG, id=int(s["id"]), torque=True,
                                            saved_offset=SERVO_CONFIG["offset"])
        # the raw reading the vendor's calibration maps to the field: raw = A^-1 (B - b);
        # with no calibration, the field in microtesla
        cal = rospy.get_param(CALIBRATION, None)
        if cal is not None:
            m = np.array(cal, float).reshape(4, 4)
            self.mag_inv, self.mag_b = np.linalg.inv(m[:3, :3]), m[:3, 3]
        else:
            self.mag_inv, self.mag_b = np.eye(3) * 1e6, np.zeros(3)
        # the accelerometer's raw reading, as the record's measured calibration gives it:
        # raw = SM^-1 (a + bias); a unit the record gives none for reads a itself
        cal = next((r["accel_calibration"] for r in (iface.get("sensors") or {}).get("imus") or []
                    if r.get("accel_calibration")), None)
        if cal is not None:
            self.acc_inv = np.linalg.inv(np.array(cal["SM"], float).reshape(3, 3))
            self.acc_bias = np.array(cal["bias"], float)
        else:
            self.acc_inv, self.acc_bias = np.eye(3), np.zeros(3)
        self.link = common.SimLink()
        common.exit_when_lost(self.link)
        self.lock = threading.Lock()
        self.state = {}
        # the board's IMU report is a queue of 1, polled once per node cycle: the pending
        # sample is replaced by each newer one, so the node never takes a stale sample
        self.imu_q: queue.Queue = queue.Queue(maxsize=1)
        self.taken = None                  # (quat, sim_time) of the last sample the node took
        # a report is computed from `taken` and queued in one step against the node's take:
        # a take in between left it the turn since an older sample, or 0/0 (a NaN rate) when
        # both reports were of the same simulated instant, which the vendor's filter keeps
        self.imu_lock = threading.Lock()
        self.pace, self.clock = 1.0, []    # simulated s per wall s; (wall, sim) of recent samples
        self.have = threading.Event()
        self.link.subscribe("state", IMU_REPORT_HZ, self._on_state, joints=True,
                            imu_sites=["imu_link"])
        self.have.wait(10)
        with self.lock:
            self.cmd = {sid: self.state[j][0] for sid, (j, _, _) in self.joint.items()
                        if j in self.state}
        self.moves = {}     # servo key -> (start rad, target rad, t0, duration)
        self.t_tick = time.monotonic()      # the last servo update (`_tick`)
        self.servo_position = {}
        self.last_battery = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ sim side

    def _on_state(self, h, _):
        with self.lock:
            self.state.update(h["joints"])
        self.have.set()
        imu = (h.get("imu") or {}).get("imu_link")
        if imu is None:
            return
        ax, ay, az = (float(a) / GRAVITY for a in self.acc_inv @ (np.array(imu["accel"], float) + self.acc_bias))
        t = h.get("sim_time")
        if "stamp" in h and t is not None:
            self.clock = [c for c in self.clock if h["stamp"] - c[0] <= PACE_WINDOW] + [(float(h["stamp"]), float(t))]
            (w0, s0), (w1, s1) = self.clock[0], self.clock[-1]
            if w1 - w0 >= 0.2 * PACE_WINDOW:
                self.pace = min(1.0, max(0.0, (s1 - s0) / (w1 - w0)))
        field = np.array(common.world_to_sensor(imu["quat"], MAG_FIELD_T))
        mx, my, mz = (float(v) for v in self.mag_inv @ (field - self.mag_b))
        with self.imu_lock:
            rate = imu["gyro"]
            if self.taken is not None and t is not None and t > self.taken[1]:
                rate = self.pace * turn_between(self.taken[0], imu["quat"]) / (t - self.taken[1])
            gx, gy, gz = (math.degrees(g) for g in rate)
            item = ((ax, ay, az, gx, gy, gz, mx, my, mz), (imu["quat"], t))
            try:
                self.imu_q.get_nowait()     # the pending sample, replaced by this newer one
            except queue.Empty:
                pass
            self.imu_q.put_nowait(item)

    def _loop(self):
        dt = 1.0 / RATE
        while True:
            t = time.monotonic()
            self._tick(t)
            time.sleep(max(0.0, dt - (time.monotonic() - t)))

    def _tick(self, t):
        """One servo update at wall time t: a timed move is where its move time puts it, and
        a move-time-0 move advances at the servo's top speed for the wall time elapsed since
        the previous update, or since the command when it came later (simulator spec §3
        Timing: a late update does not slow the servo)."""
        with self.lock:
            last, self.t_tick = self.t_tick, t
            for sid, (a, b, t0, dur) in list(self.moves.items()):
                if dur > 0:
                    f = min(1.0, (t - t0) / dur)
                    self.cmd[sid] = a + (b - a) * f
                    done = f >= 1.0
                else:  # move time 0: the servo's top speed
                    step = SERVO_SPEED * max(0.0, t - max(last, t0))
                    cur = self.cmd.get(sid, b)
                    self.cmd[sid] = b if abs(b - cur) <= step else cur + math.copysign(step, b - cur)
                    done = self.cmd[sid] == b
                if done:
                    del self.moves[sid]
            cmd = {self.joint[sid][0]: v for sid, v in self.cmd.items() if sid in self.joint}
        self.link.ctrl(cmd)

    def _pulse_to_rad(self, sid, pulse):
        _, init, k = self.joint[sid]
        return (float(pulse) - init) / k

    def _rad_to_pulse(self, sid, rad):
        _, init, k = self.joint[sid]
        return int(round(init + rad * k))

    # ------------------------------------------------------------------ SDK API

    def enable_reception(self, enable=True):
        self.enable_recv = enable

    def _servos(self, servo_id):
        """The servos (keys) that answer to an id now: none, one, or every servo set_id
        gave that id; the broadcast id 254 reaches every servo on the bus (import.md,
        Estimates, "Servo id 254")."""
        sid = int(servo_id)
        if sid == BROADCAST_ID:
            return list(self.servo)
        return [key for key, s in self.servo.items() if s["id"] == sid]

    def _one(self, servo_id):
        """The servo whose reply a read of an id gets, or None: no servo has that id, or
        several have it and none answers alone (module docstring)."""
        keys = self._servos(servo_id)
        return keys[0] if len(keys) == 1 else None

    def _read(self, servo_id, field):
        with self.lock:
            key = self._one(servo_id)
            return None if key is None else self.servo[key][field]

    def _target(self, key, pulse):
        """A commanded pulse as the servo goes to it: within its angle limit and the
        0-1000 working range."""
        lo, hi = self.servo[key]["angle_limit"]
        lo, hi = max(lo, SERVO_RANGE[0]), min(hi, SERVO_RANGE[1])
        return max(lo, min(hi, pulse))

    def bus_servo_set_position(self, duration, positions):
        """The SDK's packet (ros_robot_controller_sdk.py L438-L444): the move time as
        int(duration * 1000) in two bytes (so modulo 65536 ms), then each (id, pulse) packed
        '<BH' after it is stored as the servo's last position -- an id over 255 or a pulse
        outside 0-65535 raises struct.error there, and nothing of the message is sent. What
        the board does with a pulse over 1000 is in no pinned source; the simulated servo
        stops at its 0-1000 working range, and at its angle limit."""
        ms = int(duration * 1000) & 0xFFFF
        sent = []
        for sid, pulse in positions:
            self.servo_position[str(sid)] = pulse
            struct.pack("<BH", sid, pulse)
            sent.append((int(sid), int(pulse)))
        now = time.monotonic()
        with self.lock:
            for sid, pulse in sent:
                for key in self._servos(sid):
                    target = self._pulse_to_rad(key, self._target(key, pulse))
                    start = self.cmd.get(key, target)
                    self.moves[key] = (start, target, now, ms / 1000.0)

    def bus_servo_read_position(self, servo_id, fake=False):
        if fake:
            return self.servo_position.get(str(servo_id))
        with self.lock:
            key = self._one(servo_id)
            if key is None or self.joint[key][0] not in self.state:
                return None
            return [self._rad_to_pulse(key, self.state[self.joint[key][0]][0])]

    def bus_servo_stop(self, servo_id):
        """The SDK packs every id '<B' (struct.error, nothing sent, for one over 255)."""
        struct.pack("<" + "B" * len(servo_id), *servo_id)
        with self.lock:
            for sid in servo_id:
                for key in self._servos(sid):
                    self.moves.pop(key, None)

    def bus_servo_read_id(self, servo_id=254):
        v = self._read(servo_id, "id")
        return None if v is None else [v]

    def bus_servo_read_offset(self, servo_id):
        v = self._read(servo_id, "offset")
        return None if v is None else [v]

    # The pinned node's get_state also asks for `bus_servo_read_voltage` and
    # `bus_servo_read_torque`, which the pinned SDK does not have (its names are
    # bus_servo_read_vin / bus_servo_read_torque_state): as on the robot, those requests
    # raise in the node. The fake has the SDK methods the node calls, under the SDK's own
    # names -- nothing the SDK lacks.

    def bus_servo_read_temp(self, servo_id):
        return None if self._read(servo_id, "id") is None else [SERVO_TEMP]

    def bus_servo_read_temp_limit(self, servo_id):
        """Written as a signed byte ('<b'), read back unsigned ('<BBbB',
        ros_robot_controller_sdk.py#L483-L484)."""
        v = self._read(servo_id, "temp_limit")
        return None if v is None else [v & 0xFF]

    def bus_servo_read_angle_limit(self, servo_id):
        v = self._read(servo_id, "angle_limit")
        return None if v is None else list(v)

    def bus_servo_read_vin_limit(self, servo_id):
        v = self._read(servo_id, "vin_limit")
        return None if v is None else list(v)

    def _write(self, servo_id, packet, **fields):
        """A configuration write: packed as the SDK packs it (struct.error, nothing sent),
        stored in every servo answering to the id, then the SDK's pause."""
        struct.pack(*packet)
        with self.lock:
            for key in self._servos(servo_id):
                self.servo[key].update(fields)
        time.sleep(CONFIG_WRITE_S)

    def bus_servo_enable_torque(self, servo_id, enable):
        """Torque off unpowers each servo answering to the id (its actuator applies no
        force); torque on powers it again, holding where its joint is then."""
        struct.pack("<BB", 0x0B if enable else 0x0C, servo_id)
        on = bool(enable)
        with self.lock:
            keys = self._servos(servo_id)
            hold = {}
            for key in keys:
                joint = self.joint[key][0]
                if on and not self.servo[key]["torque"] and joint in self.state:
                    self.moves.pop(key, None)
                    self.cmd[key] = self.state[joint][0]
                    hold[joint] = self.cmd[key]
                self.servo[key]["torque"] = on
        if hold:
            self.link.ctrl(hold)        # the hold target first, then the force
        for key in keys:
            self.link.power(self.joint[key][0], on)
        time.sleep(CONFIG_WRITE_S)

    def bus_servo_set_id(self, servo_id_now, servo_id_new):
        self._write(servo_id_now, ("<BBB", 0x10, servo_id_now, servo_id_new),
                    id=int(servo_id_new))

    def bus_servo_set_offset(self, servo_id, offset):
        self._write(servo_id, ("<BBb", 0x20, servo_id, int(offset)), offset=int(offset))

    def bus_servo_save_offset(self, servo_id):
        struct.pack("<BB", 0x24, servo_id)
        with self.lock:
            for key in self._servos(servo_id):
                self.servo[key]["saved_offset"] = self.servo[key]["offset"]
        time.sleep(CONFIG_WRITE_S)

    def bus_servo_set_angle_limit(self, servo_id, limit):
        lo, hi = int(limit[0]), int(limit[1])
        self._write(servo_id, ("<BBHH", 0x30, servo_id, lo, hi), angle_limit=(lo, hi))

    def bus_servo_set_vin_limit(self, servo_id, limit):
        lo, hi = int(limit[0]), int(limit[1])
        self._write(servo_id, ("<BBHH", 0x34, servo_id, lo, hi), vin_limit=(lo, hi))

    def bus_servo_set_temp_limit(self, servo_id, limit):
        self._write(servo_id, ("<BBb", 0x38, servo_id, int(limit)), temp_limit=int(limit))

    def get_imu(self):
        if not self.enable_recv:
            return None
        with self.imu_lock:
            try:
                sample, self.taken = self.imu_q.get_nowait()
            except queue.Empty:
                return None
            if self.taken[1] is None:
                self.taken = None
            return sample

    def get_battery(self):
        if not self.enable_recv:
            return None
        now = time.monotonic()
        if now - self.last_battery >= 1.0:
            self.last_battery = now
            return 11100
        return None

    def get_button(self):
        return None

    def get_gamepad(self):
        return None

    def get_sbus(self):
        return None

    def pwm_servo_read_offset(self, servo_id):
        return [0]

    def pwm_servo_read_position(self, servo_id):
        return [1500]
