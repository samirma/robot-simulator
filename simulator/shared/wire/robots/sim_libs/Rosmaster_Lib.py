"""The ROSMASTER expansion board, simulated: a drop-in `Rosmaster_Lib` for the vendor's
unchanged `Mcnamu_X3plus.py` driver (yahboomcar_bringup), put first on its PYTHONPATH.

Where the real library talks to the STM32 board over serial, this one talks to the
simulation. It reproduces the board firmware behaviour recorded in the robot
specification's interface file (robots_specs/rosmaster_x3_plus/ros.yml):

* `set_car_motion(vx, vy, wz)`: the library sends each value as the int16 of value*1000
  (mm/s, mrad/s; a value outside int16 cannot be packed, and nothing is sent), then the
  firmware's FUNC_MOTION path: vx and vy clamped to +-0.7 m/s, its mecanum mixing (motor
  order L1, L2, R1, R2), each wheel clamped to +-0.7 m/s at the rim, an all-zero command
  (after that quantisation) brakes; the four wheels' velocity servos in the simulation are
  the motors. No watchdog, and no IMU yaw-hold (the firmware applies it only to FUNC_CAR_RUN
  commands with the adjust bit, which the driver never sends).
* `get_motion_data()`: the chassis velocity from the wheel encoders (the simulated wheels'
  speeds through the inverse mixing), times the pace of the simulation (simulated seconds per
  wall second over the last second of state samples, 1 when it keeps real time): the vendor's
  odometry integrates these speeds over wall time, so when the simulation falls behind real
  time (its real-time factor below 1) unscaled speeds would make the odometry report motion
  the robot never made. The gyroscope's rates are scaled the same way for the IMU filter.
* `set_uart_servo_angle_array(angles, run_time)` / `set_uart_servo_angle(id, angle, t)`:
  bus servos 1-6 move to their angles over run_time ms (servo deg 90 = joint zero;
  servo 6, the gripper, 30 deg open .. 180 deg closed), run_time as the library sends it
  (V3.3.9, L808-L818 and L679-L689): the array form clamps it to 0..2000 ms, the single
  servo form clamps it to at most 2000 ms and refuses a negative one, and either packs the
  int16 of its whole ms. An out-of-range array (or one with fewer than six angles) is
  ignored with the library's message, as is a single servo's out-of-range angle or negative
  run_time; an id outside 1-6 sends nothing. `get_uart_servo_angle_array()` reads the simulated joints
  back in servo degrees.
* accelerometer (m/s^2) and gyroscope (rad/s) from the IMU site; magnetometer from a fixed
  local geomagnetic field (estimate: 22 uT horizontal north, 42 uT down) in microtesla, each
  component in the board's encoding (`board_mag`); battery 12.3 V and firmware version 3.5
  (estimates: not simulated quantities).
"""

from __future__ import annotations

import collections
import math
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
from robots import _plan  # noqa: E402

WHEELS = ["front_left_joint", "back_left_joint", "front_right_joint", "back_right_joint"]
SERVOS = ["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint4", "arm_joint5", "grip_joint"]
SERVO_RANGE = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270), (0, 180)]
RATE = 100.0
#: the window (wall s) over which the pace of simulated time is measured
PACE_WINDOW = 1.0
#: the local field the magnetometer reads, in microtesla (common.MAG_FIELD_WORLD is in gauss)
MAG_FIELD_UT = tuple(100.0 * g for g in common.MAG_FIELD_WORLD)


def board_mag(ut: float) -> float:
    """One magnetometer component as the driver gets it (ros.yml /mag/mag_raw): the firmware
    sends the low 16 bits of int(uT * 1000), truncated toward zero, and the library unpacks
    them as a signed int16 times 1/1000, so a component outside -32.768..32.767 uT wraps by
    65.536 uT."""
    raw = struct.pack("<H", int(ut * 1000) & 0xFFFF)
    return struct.unpack("<h", raw)[0] * (1 / 1000)


def servo_to_rad(i: int, deg: float) -> float:
    if i == 5:  # gripper: 30..180 deg -> 0..90 deg (np.interp clamps), then zero at 90
        deg = (min(max(deg, 30.0), 180.0) - 30.0) * 90.0 / 150.0
    return math.radians(deg - 90.0)


def rad_to_servo(i: int, rad: float) -> float:
    deg = math.degrees(rad) + 90.0
    if i == 5:
        deg = 30.0 + deg * 150.0 / 90.0
    return deg


class Rosmaster:
    def __init__(self, car_type=1, com="/dev/myserial", delay=0.002, debug=False):
        self.k = common.motion_row(common.interface(), "drive")["kinematics"]
        self.r = float(self.k["wheel_radius"])
        self.vmax = float(self.k.get("wheel_speed_limit", 0.7))
        self.link = common.SimLink()
        common.exit_when_lost(self.link)
        self.lock = threading.Lock()
        self.state = {}
        self.imu = {}
        self.pace = 1.0                       # simulated s per wall s (PACE_WINDOW)
        self.clock = collections.deque()      # (wall stamp, sim_time) of the recent samples
        self.have = threading.Event()
        self.link.subscribe("state", 50.0, self._on_state, joints=True, imu_sites=["imu_link"])
        self.have.wait(10)
        self.servo_cmd = [self.state[j][0] for j in SERVOS] if self.have.is_set() else [0.0] * 6
        self.moves = [None] * 6    # per servo: (start value, target, t0, duration)
        self.wheel_cmd = [0.0] * 4
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ sim side

    def _on_state(self, h, _):
        with self.lock:
            self.state.update(h["joints"])
            self.imu = h.get("imu", {}).get("imu_link", self.imu)
            if "stamp" in h and "sim_time" in h:
                self.clock.append((float(h["stamp"]), float(h["sim_time"])))
                while self.clock[-1][0] - self.clock[0][0] > PACE_WINDOW:
                    self.clock.popleft()
                (w0, s0), (w1, s1) = self.clock[0], self.clock[-1]
                if w1 - w0 >= 0.2 * PACE_WINDOW:
                    self.pace = min(1.0, max(0.0, (s1 - s0) / (w1 - w0)))
        self.have.set()

    def _loop(self):
        dt = 1.0 / RATE
        while True:
            t = time.monotonic()
            with self.lock:
                for i, mv in enumerate(self.moves):
                    if mv is None:
                        continue
                    a, b, t0, dur = mv
                    f = 1.0 if dur <= 0 else min(1.0, (t - t0) / dur)
                    self.servo_cmd[i] = a + (b - a) * f
                    if f >= 1.0:
                        self.moves[i] = None
                cmd = dict(zip(SERVOS, self.servo_cmd))
                cmd.update(zip(WHEELS, self.wheel_cmd))
            self.link.ctrl(cmd)
            time.sleep(max(0.0, dt - (time.monotonic() - t)))

    # ------------------------------------------------------------------ board API

    def set_car_type(self, car_type):
        pass

    def create_receive_threading(self):
        pass

    def set_car_motion(self, v_x, v_y, v_z):
        # the library packs int16(value * 1000) (Rosmaster_Lib.py L558-L577): truncated to
        # whole mm/s and mrad/s, so a command under 1 mm/s is zero, and all-zero brakes
        q = [int(float(v) * 1000) for v in (v_x, v_y, v_z)]
        try:
            struct.pack("<hhh", *q)
        except struct.error as exc:
            print(f"set_car_motion: {exc}")
            return
        vx, vy, wz = (v / 1000.0 for v in q)
        # the firmware clamps vx and vy to +-700 mm/s before mixing (app_motion.c L384-L392)
        vx, vy = (max(-self.vmax, min(self.vmax, v)) for v in (vx, vy))
        fl, fr, rl, rr = (max(-self.vmax, min(self.vmax, v))
                          for v in _plan.mecanum_rim(self.k, vx, vy, wz))
        with self.lock:
            self.wheel_cmd = [v / self.r for v in (fl, rl, fr, rr)]    # motor order WHEELS

    def get_motion_data(self):
        with self.lock:
            fl, bl, fr, br = (self.state.get(j, [0, 0, 0])[1] for j in WHEELS)
            pace = self.pace
        vx, vy, wz = (v * pace for v in _plan.mecanum_fk(self.k, [fl, fr, bl, br]))
        return round(vx, 3), round(vy, 3), round(wz, 3)

    def _servo_move(self, i, deg, run_time):
        """Servo `i` (0-5) to `deg` over `run_time` ms, as the library has already clamped
        it: the int16 of the whole ms it packs."""
        target = servo_to_rad(i, deg)
        dur = int(run_time) / 1000.0
        with self.lock:
            while len(self.moves) < 6:
                self.moves.append(None)
            self.moves[i] = (self.servo_cmd[i], target, time.monotonic(), dur)

    def set_uart_servo_angle_array(self, angle_s=[90, 90, 90, 90, 90, 180], run_time=500):
        # the library (L808-L818): all six angles in range, else 'angle_s input error!'
        # (fewer than six: its IndexError, caught); run_time clamped to 0..2000 ms
        try:
            ok = all(lo <= angle_s[i] <= hi for i, (lo, hi) in enumerate(SERVO_RANGE))
        except IndexError:
            print("---set_uart_servo_angle_array error!---")
            return
        if not ok:
            print("angle_s input error!")
            return
        run_time = min(max(run_time, 0), 2000)
        for i in range(6):
            self._servo_move(i, angle_s[i], run_time)

    def set_uart_servo_angle(self, s_id, s_angle, run_time=500):
        # the library (L711-L750, then set_uart_servo L679-L689): an id outside 1-6 sends
        # nothing; an angle out of its servo's range 'angle_<id> set error!'; a negative
        # run_time 'set uart servo input error'; run_time over 2000 ms clamped to 2000
        i = int(s_id) - 1
        if not 0 <= i < 6:
            return
        if not SERVO_RANGE[i][0] <= s_angle <= SERVO_RANGE[i][1]:
            print(f"angle_{i + 1} set error!")
            return
        if run_time < 0:
            print("set uart servo input error")
            return
        self._servo_move(i, s_angle, min(run_time, 2000))

    def get_uart_servo_angle_array(self):
        with self.lock:
            return [int(round(rad_to_servo(i, self.state[j][0]))) if j in self.state else -1
                    for i, j in enumerate(SERVOS)]

    def get_accelerometer_data(self):
        with self.lock:
            a = self.imu.get("accel", [0.0, 0.0, 9.81])
        return tuple(round(x, 4) for x in a)

    def get_gyroscope_data(self):
        with self.lock:
            g = self.imu.get("gyro", [0.0, 0.0, 0.0])
            pace = self.pace
        return tuple(round(x * pace, 4) for x in g)

    def get_magnetometer_data(self):
        with self.lock:
            q = self.imu.get("quat", [1.0, 0.0, 0.0, 0.0])
        return tuple(board_mag(v) for v in common.world_to_sensor(q, MAG_FIELD_UT))

    def get_battery_voltage(self):
        return 12.3

    def get_version(self):
        return 3.5

    def set_colorful_effect(self, effect, speed=255, parm=255):
        pass

    def set_beep(self, on_time):
        pass

    def set_pid_param(self, kp, ki, kd, forever=False):
        pass
