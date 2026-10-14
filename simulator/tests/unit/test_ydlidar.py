"""The simulated ydlidar_ros_driver (wire/robots/_ros1_drivers.YdLidar, and the ROSMASTER's
`Lidar4Ros` on it), without ROS: the ROSMASTER's YDLIDAR 4ROS reports the intensities its
record states -- the SDK's default quality, 10, at each reported range and 0 where there is
none, and 10 for each /point_cloud point (robots_specs/rosmaster_x3_plus/ros.yml
sensors.lidars[].intensity) -- and the scan geometry and timing the record derives from the
SDK; the myAGV's X2L its recorded 0.0 and its own geometry (simulator spec §3 Robot
authority, Real-robot fidelity; §5 Acceptance bounds)."""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SHARED = Path(__file__).resolve().parents[3] / "simulator" / "shared"
for p in (str(SHARED), str(SHARED / "wire")):
    if p not in sys.path:
        sys.path.insert(0, p)


class Msg:
    def __init__(self, *a, **kw):
        self.header = types.SimpleNamespace(stamp=None, frame_id="")
        self.args = a
        self.__dict__.update(kw)


@pytest.fixture
def lidar(monkeypatch, request):
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    module("geometry_msgs")
    module("geometry_msgs.msg", Point32=lambda x, y, z: (x, y, z))
    module("sensor_msgs")
    module("sensor_msgs.msg", ChannelFloat32=lambda name, values: (name, values))
    monkeypatch.setenv("RSIM_ROBOT", request.param)

    import common

    class Link:
        def subscribe(self, stream, rate, callback, **params):
            self.stream, self.rate, self.params = stream, rate, params
            return 1

    class Node:
        name = "/ydlidar_lidar_publisher"
        iface = common.interface()

        def __init__(self):
            self.sent = {}
            self.pub = {"/scan": None, "/point_cloud": None}
            self.link = Link()

        def new(self, topic, stamp=None):
            return Msg()

        def publish(self, topic, msg):
            self.sent.setdefault(topic, []).append(msg)

    node = Node()
    # the node's behaviour as the robot's wire runs it
    lid = importlib.import_module(f"robots.{request.param}").BEHAVIOURS[node.name](node)
    lid.start()                                            # subscribes the simulation's rays
    return node, lid


def rays(node) -> np.ndarray:
    """The angles of the rays the lidar asked the simulation to cast, as it casts them
    (sensors.lidar_scan: evenly from angle_min to angle_max)."""
    p = node.link.params
    n = int(p["samples"])
    return p["angle_min"] + np.arange(n) * ((p["angle_max"] - p["angle_min"]) / max(n - 1, 1))


def scan(lid, node):
    ranges = np.full(len(rays(node)), 2.0, np.float32)
    ranges[::3] = np.inf                                   # no return
    lid._scan({"stamp": 1.0}, ranges.tobytes())
    return ranges, node.sent["/scan"][-1], node.sent["/point_cloud"][-1]


@pytest.mark.parametrize("lidar", ["rosmaster_x3_plus"], indirect=True)
def test_rosmaster_intensities_are_the_recorded_default_quality(lidar):
    node, lid = lidar
    it = lid.row["intensity"]
    assert (it["valid"], it["invalid"]) == (10.0, 0.0)
    ranges, msg, pc = scan(lid, node)
    assert len(msg.intensities) == len(msg.ranges) == lid.n
    for r, i in zip(msg.ranges, msg.intensities):
        assert i == (10.0 if math.isfinite(r) else 0.0)
    (name, values), (sname, _) = pc.channels
    assert name == "intensities" and sname == "stamps"
    assert len(values) == len(pc.points) == int(np.isfinite(ranges).sum())
    assert set(values) == {10.0}


@pytest.mark.parametrize("lidar", ["myagv"], indirect=True)
def test_myagv_intensities_are_its_records(lidar):
    """The myAGV's X2L, as its record states (an estimate: the recorded SDK revision settles
    the X2L's intensity width at 0 bits): intensities all 0.0, as many as ranges, and 0.0
    per /point_cloud point."""
    node, lid = lidar
    it = lid.row["intensity"]
    assert (it["valid"], it["invalid"], it["basis"]) == (0.0, 0.0, "estimate")
    ranges, msg, pc = scan(lid, node)
    assert msg.intensities == [0.0] * len(msg.ranges) and len(msg.ranges) == lid.n
    (name, values), _ = pc.channels
    assert name == "intensities" and values == [0.0] * len(pc.points)


@pytest.mark.parametrize("lidar", ["myagv"], indirect=True)
def test_a_record_without_intensity_gets_none(lidar):
    """Only a lidar no ydlidar_ros_driver publishes may lack the record (the schema refuses
    it for one that does); the wire then states no intensities."""
    node, lid = lidar
    lid.intensity = None
    _, msg, pc = scan(lid, node)
    assert msg.intensities == []


@pytest.mark.parametrize("lidar", ["myagv", "rosmaster_x3_plus"], indirect=True)
def test_stop_scan_stops_the_lidar_until_start_scan(lidar):
    """/stop_scan and /start_scan as recorded (ros.yml services): stop_scan turns the lidar
    off -- no /scan and no /point_cloud -- and always answers; start_scan turns it on again,
    the scans resuming; neither has a watchdog, so the lidar stays as the last call left it."""
    node, lid = lidar
    scan(lid, node)
    assert lid.on_service("/stop_scan", Msg()) is None          # the default (empty) answer
    before = {t: len(m) for t, m in node.sent.items()}
    for _ in range(3):
        lid._scan({"stamp": 2.0}, np.full(len(rays(node)), 2.0, np.float32).tobytes())
    assert {t: len(m) for t, m in node.sent.items()} == before
    assert lid.on_service("/start_scan", Msg()) is None
    scan(lid, node)
    assert {t: len(m) for t, m in node.sent.items()} == {t: n + 1 for t, n in before.items()}


def param(node, name):
    return next(p["value"] for p in node.iface["parameters"] if p["name"] == name)


@pytest.mark.parametrize("lidar", ["rosmaster_x3_plus"], indirect=True)
def test_rosmaster_scan_is_the_records_derived_geometry(lidar):
    """ros.yml sensors.lidars[ydlidar_4ros] notes and the /scan row, derived from the YDLidar
    SDK for a TG device reporting the launch's sample_rate (20 kHz) and frequency (10 Hz):
    fixed size int(20000 / 9.9) = 2020, angle_increment 2 pi / 2019, ranges
    int((angle_max - angle_min) / angle_increment + 1) = 954 cells, time_increment 1 / 20 kHz
    = 5e-5 s and scan_time (2000 - 1) / 20 kHz = 0.09995 s. About 2000 nodes per revolution,
    0.18 deg apart, each in cell ceil((angle - angle_min) / angle_increment): with a return
    everywhere 944 or 945 cells hold one and the others are inf."""
    node, lid = lidar
    me = node.name
    assert (param(node, f"{me}/sample_rate"), param(node, f"{me}/frequency")) == (20, 10.0)
    ranges, msg, pc = scan(lid, node)
    assert msg.angle_increment == pytest.approx(2 * math.pi / 2019, rel=1e-12)
    assert round(msg.angle_increment, 10) == 0.0031120284
    assert len(msg.ranges) == len(msg.intensities) == lid.row["samples"] == 954
    assert msg.time_increment == pytest.approx(5.0e-05, rel=1e-12)
    assert msg.scan_time == pytest.approx(0.09995, rel=1e-12)
    assert (msg.angle_min, msg.angle_max) == (lid.row["angle_min"], lid.row["angle_max"])
    # the simulation casts one ray per node: 1 / 2000 of a turn apart, inside the angle limits
    ang = rays(node)
    step = 2 * math.pi / 2000
    assert np.diff(ang) == pytest.approx(step, rel=1e-9)
    assert msg.angle_min <= ang[0] < msg.angle_min + step
    assert msg.angle_max - step < ang[-1] <= msg.angle_max
    assert node.link.rate == 10.0
    # a return at every node
    lid._scan({"stamp": 1.0}, np.full(len(ang), 2.0, np.float32).tobytes())
    msg, pc = node.sent["/scan"][-1], node.sent["/point_cloud"][-1]
    full = np.isfinite(msg.ranges)
    assert 944 <= full.sum() <= 945
    assert all(r == math.inf for r in np.asarray(msg.ranges)[~full])      # invalid_range_is_inf
    assert len(pc.points) == len(ang)


@pytest.mark.parametrize("lidar", ["rosmaster_x3_plus"], indirect=True)
def test_rosmaster_nodes_fill_the_drivers_cells_and_cloud(lidar):
    """Each node goes to cell ceil((angle - angle_min) / angle_increment), one past the last
    cell to none (ydlidar_ros_driver.cpp L210-L218); /point_cloud lists the nodes inside the
    angle limits in order, the points with a return stamped i * time_increment, i the node's
    index in that list, counting the nodes without one (the /point_cloud row)."""
    node, lid = lidar
    ang = rays(node)
    n, inc = 954, 2 * math.pi / 2019
    amin = lid.row["angle_min"]
    rng = (1.0 + 0.001 * np.arange(len(ang))).astype(np.float32)
    rng[5::7] = np.inf                                     # no return
    lid._scan({"stamp": 1.0}, rng.tobytes())
    msg, pc = node.sent["/scan"][-1], node.sent["/point_cloud"][-1]
    want = np.full(n, np.inf, np.float32)
    for a, r in zip(ang, rng):
        cell = math.ceil((a - amin) / inc)
        if 0 <= cell < n and np.isfinite(r):
            want[cell] = r
    assert np.array_equal(np.asarray(msg.ranges, np.float32), want)
    hit = np.isfinite(rng)
    assert [p[0] for p in pc.points] == pytest.approx(rng[hit] * np.cos(ang[hit]), abs=1e-6)
    assert [p[1] for p in pc.points] == pytest.approx(rng[hit] * np.sin(ang[hit]), abs=1e-6)
    (_, values), (_, stamps) = pc.channels
    assert stamps == pytest.approx([i * 5e-5 for i in np.nonzero(hit)[0]], abs=1e-12)
    assert values == [10.0] * int(hit.sum())


@pytest.mark.parametrize("lidar", ["myagv"], indirect=True)
def test_myagv_scan_keeps_its_records_geometry(lidar):
    """The myAGV's X2L (robots_specs/myagv/ros.yml sensors.lidars[lidar] notes): 400 cells over
    -pi..pi, angle_increment 2 pi / (400 - 1), one ray per cell; scan_time the scan period and
    /point_cloud stamps the cell's index times scan_time / 400."""
    node, lid = lidar
    p = node.link.params
    assert (p["angle_min"], p["angle_max"], p["samples"]) == (-3.14159265, 3.14159265, 400)
    ranges, msg, pc = scan(lid, node)
    assert msg.angle_increment == pytest.approx(2 * 3.14159265 / 399, rel=1e-12)
    assert round(msg.angle_increment, 6) == 0.015747
    assert len(msg.ranges) == 400
    assert (msg.scan_time, msg.time_increment) == (0.1, 0.1 / 400)
    (_, _), (_, stamps) = pc.channels
    got = np.asarray(msg.ranges)
    hit = np.nonzero((got >= 0.1) & (got <= 12.0))[0]      # outside the ignore_array sector
    assert 0 < len(hit) < np.isfinite(ranges).sum()
    assert stamps == [float(i * 0.1 / 400) for i in hit]
