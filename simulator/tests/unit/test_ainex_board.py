"""The AiNex's simulated controller board (wire/robots/sim_libs/ainex_board.Board), without
ROS: its IMU report is a queue of 1 (robots_specs/ainex/ros.yml), so the node, which stamps
what it reads with the time it reads it, always gets the newest sample (simulator spec §3
Timing: stale samples are not restamped as newly acquired); each servo turns its URDF joint
the way the record's joint directions say, so the model's home is the boot's init pose;
torque off unpowers a servo, and each servo keeps the id and configuration written to it."""

from __future__ import annotations

import sys
import types
from pathlib import Path

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire"), str(SHARED / "wire" / "robots" / "sim_libs")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _servo_controllers():
    """servo_controller.yaml's JointPositionControllers, from the record's copy of its map
    (robots_specs/ainex/action_groups.yml `servos`: joint -> [id, init, sign])."""
    import yaml

    import registry

    doc = yaml.safe_load((registry.get("ainex").folder_path / "action_groups.yml").read_text())
    return {f"{j}_controller": {"type": "JointPositionController", "joint_name": j,
                                "servo": {"id": sid, "init": init, "min": 1000 if sign < 0 else 0,
                                          "max": 0 if sign < 0 else 1000}}
            for j, (sid, init, sign) in doc["servos"].items()}


def _board(monkeypatch, controllers=None, extra_params=None):
    import common

    monkeypatch.setenv("RSIM_ROBOT", "ainex")
    controllers = controllers or {"head_pan_controller": {"type": "JointPositionController",
                                                          "joint_name": "head_pan",
                                                          "servo": {"id": 23, "init": 500, "min": 0,
                                                                    "max": 1000}}}
    monkeypatch.setitem(sys.modules, "rospy",
                        types.SimpleNamespace(get_param=lambda name, default=None: params.get(
                            name, default)))
    # the parameters the board reads: the controller's servo map, and the boot's (the
    # record's) magnetometer calibration
    params = {"/ainex_controller/controllers": controllers,
              "/ros_robot_controller/calibration": common.param(
                  common.interface(), "/ros_robot_controller/calibration"),
              **(extra_params or {})}

    class Link:
        """The simulation, as far as the board talks to it: what it was sent, in order."""

        def __init__(self, *a, **kw):
            self.lost = types.SimpleNamespace(wait=lambda: None, is_set=lambda: False)
            self.sent = []

        def subscribe(self, stream, rate, callback, **params):
            callback({"joints": {j: [0.0, 0.0, 0.0] for j in joints}}, b"")
            return 1

        def ctrl(self, values):
            self.sent.append(("ctrl", dict(values)))

        def power(self, actuator, on):
            self.sent.append(("power", actuator, on))

    joints = [c["joint_name"] for c in controllers.values()]
    monkeypatch.setattr(common, "SimLink", Link)
    monkeypatch.setattr(common, "exit_when_lost", lambda link, cleanup=None: None)
    monkeypatch.syspath_prepend(str(Path(common.__file__).resolve().parent / "robots" / "sim_libs"))
    import ainex_board

    # no servo loop: the board's API is under test
    monkeypatch.setattr(ainex_board.threading, "Thread",
                        lambda *a, **kw: types.SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(ainex_board, "CONFIG_WRITE_S", 0.0)
    return ainex_board, ainex_board.Board()


def _head(monkeypatch):
    """A board with the two head servos, pan 23 and tilt 24."""
    return _board(monkeypatch, {f"head_{j}_controller": {
        "type": "JointPositionController", "joint_name": f"head_{j}",
        "servo": {"id": sid, "init": 500, "min": 0, "max": 1000}}
        for j, sid in (("pan", 23), ("tilt", 24))})


def test_imu_report_is_a_queue_of_one(monkeypatch):
    ainex_board, board = _board(monkeypatch)
    board.enable_reception(True)

    def state(ax):
        return {"joints": {}, "imu": {"imu_link": {"accel": [ax, 0.0, 9.80665],
                                                   "gyro": [0.0, 0.0, 0.0],
                                                   "quat": [1.0, 0.0, 0.0, 0.0]}}}

    board._on_state(state(1.0 * ainex_board.GRAVITY), b"")
    board._on_state(state(2.0 * ainex_board.GRAVITY), b"")
    first = board.get_imu()
    assert first is not None and abs(first[0] - 2.0) < 1e-9   # the newer sample
    assert board.get_imu() is None                              # nothing older is left


#: imu_calib.yaml at the pinned Hiwonder/ainex revision (src/ainex_calibration/config), the
#: accelerometer calibration /imu_calib applies: corrected = SM raw - bias, m/s^2
IMU_CALIB = {"SM": [1.004811881631405, 0.005598202036732836, -0.004483863049147996,
                    -0.02164561883441042, 0.9990390056104881, 0.05252327041692323,
                    -0.01057121624399493, -0.04241740866065351, 1.000121897589685],
             "bias": [0.5600219843015065, 0.2545693087491484, -0.1404977336419296]}


def test_the_accelerometer_reads_what_the_calibration_maps_to_the_acceleration(monkeypatch, tmp_path):
    """/ros_robot_controller/imu_raw is the board's raw reading (g x 9.80665 m/s^2) and
    /imu_corrected = SM raw - bias with the boot's imu_calib.yaml: the board reports the raw
    reading that maps to the simulated acceleration, so /imu_corrected reads |a| = 9.81 at
    rest. Fed the acceleration itself it read 9.63, and imu_complementary_filter, which
    re-estimates its gyro bias only while |a| is within 0.1 of 9.81, never re-estimated it."""
    import numpy as np
    import yaml

    calib = tmp_path / "imu_calib.yaml"
    calib.write_text(yaml.safe_dump(IMU_CALIB))
    ainex_board, board = _board(monkeypatch, extra_params={"/imu_calib/calib_file": str(calib)})
    board.enable_reception(True)
    sm, bias = np.array(IMU_CALIB["SM"]).reshape(3, 3), np.array(IMU_CALIB["bias"])
    for a in ([0.0, 9.80665 * 0.965, 9.80665 * 0.263], [1.5, -2.0, 9.0]):
        board._on_state({"joints": {}, "imu": {"imu_link": {
            "accel": a, "gyro": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}}, b"")
        raw = np.array(board.get_imu()[:3]) * ainex_board.GRAVITY      # the node's m/s^2
        assert np.allclose(sm @ raw - bias, a, atol=1e-9)               # imu_calib's correction
    # with no calibration file the raw reading is the acceleration
    ainex_board, board = _board(monkeypatch, extra_params={"/imu_calib/calib_file": str(tmp_path / "none")})
    board.enable_reception(True)
    board._on_state({"joints": {}, "imu": {"imu_link": {
        "accel": [0.0, 0.0, 9.80665], "gyro": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}}, b"")
    assert np.allclose(board.get_imu()[:3], [0.0, 0.0, 1.0])


def test_the_magnetometer_reads_microtesla_that_the_calibration_maps_to_the_field(monkeypatch):
    """/ros_robot_controller/mag_raw is the board's raw reading, in microtesla (ros.yml), and
    /mag = A raw + b with the boot's calibration matrix: the board reports the raw reading
    that maps to the local field B (the record's estimate, 22 uT north and 42 uT down) in
    imu_link -- at identity orientation raw = (-40.07, 63.07, -200.72), the hard-iron centre
    (-59.9, 62.8, -163.3) plus A^-1 B -- so /mag is B in tesla, turning with the robot."""
    import numpy as np

    import common

    ainex_board, board = _board(monkeypatch)
    board.enable_reception(True)
    cal = np.array(common.param(common.interface(), "/ros_robot_controller/calibration"),
                   float).reshape(4, 4)

    def mag(quat):
        board._on_state({"joints": {}, "imu": {"imu_link": {
            "accel": [0.0, 0.0, 9.80665], "gyro": [0.0, 0.0, 0.0], "quat": quat}}}, b"")
        raw = np.array(board.get_imu()[6:])
        return raw, (cal @ np.append(raw, 1.0))[:3]       # the node's calibration (#L291)

    raw, field = mag([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(raw, [-40.07, 63.07, -200.72], atol=0.01)
    assert np.allclose(field, [22e-6, 0.0, -42e-6], atol=1e-12)
    c = s = 2 ** -0.5                                         # turned 90 deg about z
    _, field = mag([c, 0.0, 0.0, s])
    assert np.allclose(field, common.world_to_sensor([c, 0.0, 0.0, s], (22e-6, 0.0, -42e-6)),
                       atol=1e-12)
    assert abs(field[1]) > 2e-5                               # north now lies along -y


def test_bus_servo_set_position_is_the_sdks_packet(monkeypatch):
    """/ros_robot_controller/bus_servo/set_position as the record has it (ros.yml command
    fields): the move time int(duration * 1000) in two bytes, so modulo 65536 ms; an id over
    255 or a pulse outside 0-65535 cannot be packed, and nothing of that message moves a
    servo, though the SDK has stored the positions before it failed."""
    import struct

    import pytest

    _, board = _board(monkeypatch)
    board.bus_servo_set_position(0.5, [[23, 600]])
    start, target, _, dur = board.moves[23]
    assert dur == 0.5 and abs(target - board._pulse_to_rad(23, 600)) < 1e-12
    board.bus_servo_set_position(70.0, [[23, 400]])          # 70000 ms wraps to 4464 ms
    assert board.moves[23][3] == 4.464
    board.bus_servo_set_position(-0.1, [[23, 450]])          # -100 ms wraps to 65436 ms
    assert board.moves[23][3] == 65.436
    before = dict(board.moves)
    for bad in ([[23, 500], [300, 500]], [[23, 70000]]):
        with pytest.raises(struct.error):
            board.bus_servo_set_position(0.5, bad)
        assert board.moves == before
    assert board.servo_position["300"] == 500 and board.servo_position["23"] == 70000


def test_a_servo_turns_its_joint_the_way_the_record_says(monkeypatch):
    """The URDF joint angle is the controller's times the joint's direction in the record
    (ros.yml model.joint_directions): head pan pulse 650, the vendor app's 'left' (a positive
    controller angle), turns the model's head_pan, whose axis is -Z, negative -- to the left."""
    ainex_board, board = _board(monkeypatch)
    import common

    assert ainex_board.joint_directions(common.interface())["head_pan"] == -1
    per_rad = ainex_board.TICKS_PER_RAD
    assert abs(board._pulse_to_rad(23, 650) - (-150 / per_rad)) < 1e-12
    assert board._rad_to_pulse(23, -150 / per_rad) == 650


def test_the_models_home_reads_back_as_the_boots_init_pose(monkeypatch):
    """Every servo at the model's `home` keyframe (URDF angles) reads back, through the
    board, as the pulse the controller sends for the recorded init pose (controller angles):
    init + round(angle * sign * 1000/240 deg) (ainex_controller.angle2pulse)."""
    import xml.etree.ElementTree as ET

    import yaml

    import registry

    folder = registry.get("ainex").folder_path
    ainex_board, board = _board(monkeypatch, _servo_controllers())
    import common

    init = common.param(common.interface(), "/ainex_controller/init_pose")
    servos = yaml.safe_load((folder / "action_groups.yml").read_text())["servos"]
    root = ET.parse(folder / "model.xml").getroot()
    joints = [j.get("name") for j in root.find("worldbody").iter("joint")]
    qpos = [float(v) for v in root.find("keyframe/key[@name='home']").get("qpos").split()]
    home = dict(zip(joints, qpos[7:]))
    assert set(home) == set(init) == set(servos)
    for joint, (sid, pulse0, sign) in servos.items():
        want = pulse0 + int(round(init[joint] * sign * ainex_board.TICKS_PER_RAD))
        assert board._rad_to_pulse(sid, home[joint]) == want, joint


def test_torque_off_unpowers_the_servo_and_torque_on_holds_where_it_is(monkeypatch):
    """/ros_robot_controller/bus_servo/set_state enable_torque (ros.yml: 0 unpowers the
    servo, the robot goes limp; non-zero powers it): torque off unpowers the servo's
    actuator in the simulation, and a position command then moves nothing; torque on holds
    the joint where it has come to (its hold target sent before the force), the pending
    move dropped. Packed '<BB' as the SDK packs it: an id over 255 sends nothing."""
    import struct

    import pytest

    _, board = _head(monkeypatch)
    link = board.link
    board.bus_servo_enable_torque(24, 0)
    assert link.sent == [("power", "head_tilt", False)] and not board.servo[24]["torque"]
    board.bus_servo_set_position(0.5, [[24, 700]])           # accepted, but no force
    board._on_state({"joints": {"head_tilt": [0.3, 0.0, 0.0]}}, b"")   # it sagged
    link.sent.clear()
    board.bus_servo_enable_torque(24, 1)
    assert link.sent == [("ctrl", {"head_tilt": 0.3}), ("power", "head_tilt", True)]
    assert board.servo[24]["torque"] and 24 not in board.moves and board.cmd[24] == 0.3
    link.sent.clear()
    board.bus_servo_enable_torque(24, 5)                      # non-zero: on, already on
    assert link.sent == [("power", "head_tilt", True)]
    link.sent.clear()
    with pytest.raises(struct.error):
        board.bus_servo_enable_torque(300, 0)
    board.bus_servo_enable_torque(30, 0)                      # no servo has id 30
    assert link.sent == []


def test_the_board_keeps_each_servos_configuration(monkeypatch):
    """set_state's configuration writes (ros.yml state[].offset, position_limit,
    voltage_limit, max_temperature_limit, save_offset) are kept per servo and read back by
    get_state, packed as the SDK packs them: offset and temperature limit as a signed byte
    (the temperature limit read back unsigned), the limits as two uint16 -- a value its
    packet cannot hold raises struct.error and changes nothing. Before any write a servo
    reads back the documented figures; a target outside the angle limit stops at it."""
    import struct

    import pytest

    ainex_board, board = _head(monkeypatch)
    assert board.bus_servo_read_offset(23) == [0]
    assert board.bus_servo_read_angle_limit(23) == [0, 1000]
    assert board.bus_servo_read_vin_limit(23) == [4500, 14500]
    assert board.bus_servo_read_temp_limit(23) == [85]
    assert board.bus_servo_read_temp(23) == [35]
    board.bus_servo_set_offset(23, -10)
    board.bus_servo_save_offset(23)
    board.bus_servo_set_offset(23, 7)
    board.bus_servo_set_angle_limit(23, [100, 900])
    board.bus_servo_set_vin_limit(23, [5000, 12600])
    board.bus_servo_set_temp_limit(23, -10)
    assert board.bus_servo_read_offset(23) == [7] and board.servo[23]["saved_offset"] == -10
    assert board.bus_servo_read_angle_limit(23) == [100, 900]
    assert board.bus_servo_read_vin_limit(23) == [5000, 12600]
    assert board.bus_servo_read_temp_limit(23) == [246]
    assert board.bus_servo_read_offset(24) == [0]             # the other servo is untouched
    for bad in (lambda: board.bus_servo_set_offset(23, 200),
                lambda: board.bus_servo_set_angle_limit(23, [-1, 900]),
                lambda: board.bus_servo_set_vin_limit(23, [0, 70000]),
                lambda: board.bus_servo_set_temp_limit(23, 128)):
        with pytest.raises(struct.error):
            bad()
    assert board.bus_servo_read_offset(23) == [7]
    assert board.bus_servo_read_angle_limit(23) == [100, 900]
    board.bus_servo_set_position(0.5, [[23, 950]])
    assert abs(board.moves[23][1] - board._pulse_to_rad(23, 900)) < 1e-12


def test_set_id_readdresses_the_servo(monkeypatch):
    """state[].target_id re-addresses the servo (ros.yml): it answers to its new id only,
    the old one reaching nothing; two servos given one id both obey it, and a read of that
    id, like one of an id no servo has, gets no answer."""
    _, board = _head(monkeypatch)
    board.bus_servo_set_id(23, 30)
    assert board.bus_servo_read_id(30) == [30] and board.bus_servo_read_id(23) is None
    board.bus_servo_set_position(0.5, [[23, 600]])
    assert board.moves == {}
    board.bus_servo_set_position(0.5, [[30, 600]])
    assert set(board.moves) == {23}                            # the pan servo, by its key
    assert board.bus_servo_read_position(30) == [500] and board.bus_servo_read_position(23) is None
    board.bus_servo_set_id(24, 30)
    board.bus_servo_set_position(0.5, [[30, 400]])
    assert set(board.moves) == {23, 24}
    assert board.bus_servo_read_id(30) is None and board.bus_servo_read_offset(30) is None
    board.bus_servo_stop([30])
    assert board.moves == {}


def test_the_broadcast_id_reaches_every_servo(monkeypatch):
    """254 is the bus's broadcast id (ros.yml bus_servo/set_position position[].id, set_state
    present_id; import.md Estimates, "Servo id 254"): a position, a stop, torque off, an
    offset, an angle limit and set_id sent to it apply to every servo, and a read of it with
    more than one servo on the bus gets None."""
    _, board = _head(monkeypatch)
    link = board.link
    board.bus_servo_set_position(0.5, [[254, 600]])
    assert set(board.moves) == {23, 24}
    assert all(abs(board.moves[k][1] - board._pulse_to_rad(k, 600)) < 1e-12 for k in (23, 24))
    board.bus_servo_stop([254])
    assert board.moves == {}
    link.sent.clear()
    board.bus_servo_enable_torque(254, 0)
    assert sorted(link.sent) == [("power", "head_pan", False), ("power", "head_tilt", False)]
    assert not board.servo[23]["torque"] and not board.servo[24]["torque"]
    board.bus_servo_set_offset(254, -5)
    board.bus_servo_save_offset(254)
    board.bus_servo_set_angle_limit(254, [100, 900])
    for sid in (23, 24):
        assert board.bus_servo_read_offset(sid) == [-5] and board.servo[sid]["saved_offset"] == -5
        assert board.bus_servo_read_angle_limit(sid) == [100, 900]
    assert board.bus_servo_read_id(254) is None and board.bus_servo_read_position(254) is None
    board.bus_servo_set_id(254, 7)
    assert board.servo[23]["id"] == board.servo[24]["id"] == 7
    assert board.bus_servo_read_id(7) is None                 # two servos share it now


def test_a_broadcast_read_on_a_one_servo_bus_answers(monkeypatch):
    """The SDK reads the id of the only servo on a bus from 254 (its default,
    ros_robot_controller_sdk.py#L465-L466): with one servo it answers with its own data."""
    _, board = _board(monkeypatch)
    assert board.bus_servo_read_id(254) == [23] and board.bus_servo_read_position(254) == [500]


def test_a_move_time_0_servo_moves_at_its_top_speed_in_elapsed_wall_time(monkeypatch):
    """Move time 0 is "as fast as the servo can" (ros.yml), 0.2 s per 60 deg; the servo
    advances by that speed times the wall time elapsed between updates, from the command on
    (simulator spec §3 Timing), whatever the update rate, so a late update does not slow it."""
    ainex_board, board = _board(monkeypatch)
    monkeypatch.setattr(ainex_board, "RATE", 7.0)              # the update rate plays no part
    board.bus_servo_set_position(0.0, [[23, 900]])
    start, target, t0, _ = board.moves[23]
    way = 1.0 if target > start else -1.0                      # head_pan turns against its axis
    board.t_tick = t0 - 1.0                                    # an update long before the command
    board._tick(t0 + 0.05)
    assert abs(board.cmd[23] - (start + way * ainex_board.SERVO_SPEED * 0.05)) < 1e-9
    board._tick(t0 + 0.10)
    assert abs(board.cmd[23] - (start + way * ainex_board.SERVO_SPEED * 0.10)) < 1e-9
    assert board.link.sent[-1] == ("ctrl", {"head_pan": board.cmd[23]})
    board._tick(t0 + 10.0)                                      # reached: the move ends there
    assert board.cmd[23] == target and 23 not in board.moves


def test_the_gyro_reports_the_turn_since_the_last_sample_taken_at_the_simulations_pace(monkeypatch):
    """A real gyro integrates between reads: the rate is the IMU site's turn since the sample the
    node last took over the simulated time between them (an instantaneous rate, sampled from a
    walking body's impacts, does not add up to its turn), times the simulation's pace (the node
    integrates over wall time)."""
    import math

    ainex_board, board = _board(monkeypatch)
    board.enable_reception(True)

    def state(yaw, t, wall, spin=50.0):
        h = math.radians(yaw) / 2
        return {"joints": {}, "stamp": wall, "sim_time": t, "imu": {"imu_link": {
            "accel": [0.0, 0.0, 9.80665], "gyro": [0.0, 0.0, spin], "quat": [math.cos(h), 0.0, 0.0, math.sin(h)]}}}

    board._on_state(state(0.0, 0.0, 100.0), b"")
    assert abs(board.get_imu()[5] - math.degrees(50.0)) < 1e-6     # nothing taken before: the instantaneous rate
    board._on_state(state(1.0, 0.01, 100.01), b"")                 # a sample the node misses
    board._on_state(state(3.0, 0.02, 100.02), b"")
    assert abs(board.get_imu()[5] - 150.0) < 1e-6                  # 3 deg in 0.02 s since the last one taken
    for k in range(1, 101):                                         # the simulation at half pace for a second
        board._on_state(state(3.0 + 0.1 * k, 0.02 + 0.005 * k, 100.02 + 0.01 * k), b"")
    assert abs(board.pace - 0.5) < 0.01 and abs(board.get_imu()[5] - 0.5 * 10.0 / 0.5) < 0.2
    board._on_state({"joints": {}, "imu": {"imu_link": {"accel": [0.0, 0.0, 9.80665], "gyro": [0.0, 0.0, 0.3],
                                                       "quat": [1.0, 0.0, 0.0, 0.0]}}}, b"")
    assert board.get_imu() is not None and board.taken is None      # no simulated time: nothing to integrate from
