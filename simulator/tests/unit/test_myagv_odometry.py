"""The myAGV's simulated base MCU and odometry driver (wire/robots/myagv.py `Odometry`), without
ROS: the MCU reports its yaw as the int16 of 0.01 deg the driver decodes (myAGV.cpp L197), and
the driver's 0.1 deg dead band (L206-L211) acts on that quantised yaw, for /odom's heading and
/imu's orientation alike (robots_specs/myagv/ros.yml /odom, /imu; simulator spec §3
Real-robot fidelity)."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire")):
    if p not in sys.path:
        sys.path.insert(0, p)


class Msg(types.SimpleNamespace):
    """A message whose nested fields appear on first use (odom.pose.pose.position.x)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        child = Msg()
        setattr(self, name, child)
        return child


@pytest.fixture
def odometry(monkeypatch):
    monkeypatch.setenv("RSIM_ROBOT", "myagv")
    import common
    from robots import myagv

    class Node:
        iface = common.interface()

        def __init__(self):
            self.sent = {}
            self.link = types.SimpleNamespace(ctrl=lambda values: None)

        def new(self, topic, stamp=None):
            return Msg()

        def publish(self, topic, msg):
            self.sent.setdefault(topic, []).append(msg)

    node = Node()
    return node, myagv.Odometry(node)


def report(odo, k, yaw_deg):
    """The k-th MCU report: the chassis at rest at a world yaw of yaw_deg."""
    half = math.radians(yaw_deg) / 2
    odo._report({"stamp": 0.01 * k, "joints": {j: (0.0, 0.0) for j in odo.wheels},
                 "base": {"quat": (math.cos(half), 0.0, 0.0, math.sin(half))},
                 "imu": {"imu_link": {"gyro": (0.0, 0.0, 0.0), "accel": (0.0, 0.0, 9.81)}}},
                None)


def heading(q):
    return math.degrees(2 * math.atan2(q.z, q.w))


def test_the_mcu_yaw_is_its_int16_of_hundredths_of_a_degree(odometry):
    _, odo = odometry
    assert odo.mcu_yaw(12.3456) == 1234 * 0.01
    assert odo.mcu_yaw(-0.019) == -1 * 0.01           # truncated toward zero
    assert odo.mcu_yaw(0.0099) == 0.0
    assert odo.mcu_yaw(400.0) == 32767 * 0.01         # the int16's range


def test_a_turn_of_0_095_deg_per_report_follows_the_quantised_sequence(odometry):
    """0.095 deg per report: the MCU reports 0.09, 0.19, 0.28, 0.38, ... deg, so the driver's
    dead band keeps exactly the steps of that sequence that reach 0.1 deg; /imu carries the
    quantised yaw itself. (The turn starts 0.001 deg past power-on, so that no sample lies on a
    0.01 deg step, where truncation would turn on rounding error.)"""
    node, odo = odometry
    n = 40
    report(odo, 0, 0.0)
    for k in range(1, n + 1):
        report(odo, k, 0.001 + 0.095 * k)
    raw = [int(0.1 + 9.5 * k) * 0.01 if k else 0.0 for k in range(n + 1)]
    assert raw[:5] == [0.0, 0.09, 0.19, 0.28, 0.38]
    acc = 0.0
    for a, b in zip(raw, raw[1:]):
        d = b - a
        acc += 0.0 if -0.1 < d < 0.1 else d
    assert 0 < acc < raw[-1]                          # some steps fall in the dead band
    assert heading(node.sent["/odom"][-1].pose.pose.orientation) == pytest.approx(acc, abs=1e-9)
    assert odo.acc_theta == pytest.approx(acc, abs=1e-12)
    imu = [heading(m.orientation) for m in node.sent["/imu"]]
    assert imu == pytest.approx(raw, abs=1e-9)


def test_imu_values_are_what_the_driver_can_decode(odometry):
    """/imu's angular_velocity and linear_acceleration are (raw - 10000) * 0.1 and * 0.001,
    raw two unsigned bytes (myAGV.cpp L176-L182; ros.yml /imu): a value outside
    [-1000.0, 5553.5] or [-10.000, 55.535] cannot reach the wire, so a collision's -30 m/s^2
    is published as -10.0 and a huge rate as 5553.5."""
    node, odo = odometry
    odo._report({"stamp": 0.0, "joints": {j: (0.0, 0.0) for j in odo.wheels},
                 "base": {"quat": (1.0, 0.0, 0.0, 0.0)},
                 "imu": {"imu_link": {"gyro": (1e4, -1e4, 0.5), "accel": (-30.0, 80.0, 9.81)}}},
                None)
    imu = node.sent["/imu"][-1]
    a, w = imu.linear_acceleration, imu.angular_velocity
    assert (a.x, a.y) == (pytest.approx(-10.0), pytest.approx(55.535))
    assert a.z == pytest.approx(9.81)
    assert (w.x, w.y) == (pytest.approx(5553.5), pytest.approx(-1000.0))
    assert w.z == pytest.approx(round(math.degrees(0.5), 1))
