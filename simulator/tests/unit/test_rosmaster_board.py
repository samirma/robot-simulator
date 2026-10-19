"""The simulated ROSMASTER expansion board (`wire/robots/sim_libs/Rosmaster_Lib.py`) answers
the driver's `set_car_motion` as the recorded firmware path does
(robots_specs/rosmaster_x3_plus/ros.yml, drive motion): vx and vy clamped to the speed
limit, the recorded mecanum mixing, each wheel clamped at the rim -- and no IMU yaw-hold,
which the firmware applies only to commands the driver never sends; its servo commands
as the library sends them (arm and gripper motions: run_time 0..2000 ms); and its
magnetometer in the board's encoded microtesla (/mag/mag_raw)."""

import importlib.util
import math
import time

import pytest

import common
import wirecheck
from conftest import SHARED


@pytest.fixture
def board(monkeypatch):
    joints = {}
    imu = {"imu_link": {"accel": [0.0, 0.0, 9.81], "gyro": [0.0, 0.0, 0.0],
                        "quat": [1.0, 0.0, 0.0, 0.0]}}

    class Link:
        def subscribe(self, stream, rate, callback, **params):
            self.callback = callback
            callback({"joints": joints, "imu": imu}, None)
            return 1

        def ctrl(self, values):
            self.sent = dict(values)

    monkeypatch.setenv("RSIM_ROBOT", "rosmaster_x3_plus")
    monkeypatch.setattr(common, "SimLink", Link)
    monkeypatch.setattr(common, "exit_when_lost", lambda link, cleanup=None: None)
    path = SHARED / "wire" / "robots" / "sim_libs" / "Rosmaster_Lib.py"
    spec = importlib.util.spec_from_file_location("Rosmaster_Lib_under_test", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    for j in lib.WHEELS + lib.SERVOS:
        joints[j] = [0.0, 0.0, 0.0]
    b = lib.Rosmaster()
    b.feed = lambda yaw: b.link.callback(
        {"joints": joints, "imu": {"imu_link": dict(imu["imu_link"], quat=[
            math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])}}, None)
    return b


def mixed(vx, vy, wz):
    k = next(m for m in wirecheck.interface("rosmaster_x3_plus")["motions"]
             if m["id"] == "drive")["kinematics"]
    s, r, vmax = k["lx_plus_ly"], k["wheel_radius"], k["wheel_speed_limit"]
    vx, vy = (max(-vmax, min(vmax, v)) for v in (vx, vy))
    rim = [vx - vy - s * wz, vx + vy - s * wz, vx + vy + s * wz, vx - vy + s * wz]
    return [max(-vmax, min(vmax, v)) / r for v in rim]


def test_set_car_motion_is_the_recorded_mixing_with_no_yaw_hold(board):
    for cmd in ((0.2, 0.0, 0.0), (0.0, -0.3, 0.5), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0)):
        board.set_car_motion(*cmd)
        assert board.wheel_cmd == pytest.approx(mixed(*cmd), abs=1e-12), cmd
    # the heading drifts off by 0.1 rad while driving straight: nothing corrects it
    board.set_car_motion(0.2, 0.0, 0.0)
    board.feed(0.1)
    time.sleep(0.1)                  # the board's loop sends the wheels a few times
    sent = [board.link.sent[j] for j in ("front_left_joint", "back_left_joint",
                                         "front_right_joint", "back_right_joint")]
    assert sent == pytest.approx(mixed(0.2, 0.0, 0.0), abs=1e-12)


def test_set_car_motion_sends_whole_millimetres(board):
    """The library sends int16(value * 1000) (ros.yml, drive command notes): a command under
    1 mm/s is zero, and an all-zero command brakes -- the wheels stop."""
    board.set_car_motion(0.2, 0.0, 0.0)
    assert board.wheel_cmd == pytest.approx(mixed(0.2, 0.0, 0.0), abs=1e-12)
    board.set_car_motion(0.0004, 0.0, 0.0)
    assert board.wheel_cmd == [0.0] * 4
    # truncated, not rounded: 0.2509 m/s is 250 mm/s, 0.0019 rad/s is 1 mrad/s
    board.set_car_motion(0.2509, -0.1999, 0.0019)
    assert board.wheel_cmd == pytest.approx(mixed(0.250, -0.199, 0.001), abs=1e-12)
    # a value int16 cannot hold is never sent: the last command stands
    board.set_car_motion(40.0, 0.0, 0.0)
    assert board.wheel_cmd == pytest.approx(mixed(0.250, -0.199, 0.001), abs=1e-12)


def test_servo_run_time_is_the_librarys(board, capsys):
    """Rosmaster_Lib V3.3.9 (ros.yml, arm and gripper run_time 0..2000 ms, L814-L818): the
    six-servo array clamps run_time to 0..2000 ms; the single-servo form clamps it to at most
    2000 ms and refuses a negative one ('set uart servo input error', nothing sent)."""
    def durations():
        return [None if mv is None else mv[3] for mv in board.moves]

    for sent, want in ((1000, 1.0), (5000, 2.0), (2000, 2.0), (-300, 0.0), (0, 0.0)):
        board.set_uart_servo_angle_array([90, 120, 30, 45, 90, 146], sent)
        assert durations() == [want] * 6, sent
    board.moves = [None] * 6
    board.set_uart_servo_angle(6, 146.0, 3000)
    assert durations() == [None] * 5 + [2.0]
    board.moves = [None] * 6
    board.set_uart_servo_angle(6, 146.0, -1)
    assert durations() == [None] * 6
    assert "set uart servo input error" in capsys.readouterr().out
    # a 5000 ms array runs over 2 s: half a second in, a quarter of the way
    board.set_uart_servo_angle_array([90, 130, 90, 90, 90, 30], 5000)
    start, target = board.moves[1][0], board.moves[1][1]
    time.sleep(0.5)
    with board.lock:
        f = (board.servo_cmd[1] - start) / (target - start)
    assert 0.2 < f < 0.35, f


def test_servo_commands_the_library_ignores(board, capsys):
    """An array with an angle out of its servo's range, or with fewer than six angles, a
    single servo's out-of-range angle and an id outside 1-6 move nothing, each with the
    library's message (none for the id)."""
    for call, said in ((lambda: board.set_uart_servo_angle_array([90, 90, 190, 90, 90, 90], 500),
                        "angle_s input error!"),
                       (lambda: board.set_uart_servo_angle_array([90, 90, 90, 90, 90], 500),
                        "---set_uart_servo_angle_array error!---"),
                       (lambda: board.set_uart_servo_angle(3, 181.0, 500), "angle_3 set error!"),
                       (lambda: board.set_uart_servo_angle(7, 90.0, 500), "")):
        board.moves = [None] * 6
        capsys.readouterr()
        call()
        assert board.moves == [None] * 6
        assert capsys.readouterr().out.strip() == said


def test_magnetometer_is_the_boards_encoded_microtesla(board):
    """/mag/mag_raw as recorded (ros.yml /mag/mag_raw notes; import.md "Estimates"): the local
    field, 22 uT north and 42 uT down, in imu_link, each component sent as the low 16 bits of
    int(uT * 1000), truncated toward zero, and read back as that int16 times 1/1000 -- so a
    component outside -32.768..32.767 uT wraps by 65.536 uT."""
    # imu_link upside down (pitch pi, as base_imu mounts it), heading north: the 42 uT down
    # along +z is published as 42 - 65.536 = -23.536
    board.link.callback({"joints": {}, "imu": {"imu_link": {"quat": [0.0, 0.0, 1.0, 0.0]}}},
                        None)
    assert board.get_magnetometer_data() == pytest.approx((-22.0, 0.0, -23.536), abs=1e-9)
    # level and turned 0.5 rad: 22 cos 0.5 = 19.3068.. and -22 sin 0.5 = -10.5473.. are
    # truncated toward zero (not rounded, not floored); -42 wraps to +23.536
    board.feed(0.5)
    assert board.get_magnetometer_data() == pytest.approx((19.306, -10.547, 23.536), abs=1e-9)


def test_speeds_follow_the_pace_of_simulated_time(board):
    """The vendor's odometry and IMU filter integrate over wall time: when the simulation runs
    at half real time, the encoder speeds and gyro rates are halved, so what they integrate is
    the motion the simulated robot made."""
    k = next(m for m in wirecheck.interface("rosmaster_x3_plus")["motions"] if m["id"] == "drive")["kinematics"]
    r = k["wheel_radius"]
    joints = {j: [0.0, 0.2 / r, 0.0] for j in ("front_left_joint", "back_left_joint",
                                              "front_right_joint", "back_right_joint")}
    imu = {"imu_link": {"accel": [0.0, 0.0, 9.81], "gyro": [0.0, 0.0, 0.4], "quat": [1.0, 0.0, 0.0, 0.0]}}
    board.link.callback({"joints": joints, "imu": imu}, None)          # no clock in the sample: pace 1
    assert board.get_motion_data()[0] == pytest.approx(0.2, abs=1e-3) and board.get_gyroscope_data()[2] == 0.4
    for i in range(11):                                               # 1 s of wall time, 0.5 s simulated
        board.link.callback({"joints": joints, "imu": imu, "stamp": 100.0 + 0.1 * i, "sim_time": 5.0 + 0.05 * i}, None)
    assert board.pace == pytest.approx(0.5)
    assert board.get_motion_data()[0] == pytest.approx(0.1, abs=1e-3) and board.get_gyroscope_data()[2] == pytest.approx(0.2)
    for i in range(11, 31):                                           # real time again: the window forgets
        board.link.callback({"joints": joints, "imu": imu, "stamp": 100.0 + 0.1 * i, "sim_time": 5.5 + 0.1 * (i - 10)}, None)
    assert board.pace == pytest.approx(1.0) and board.get_motion_data()[0] == pytest.approx(0.2, abs=1e-3)
