"""The judging half of the end-to-end lidar check for a lidar on the YDLidar SDK's fixed-size
path (e2e/test_robots.py `ydlidar_fixed_size`, `ydlidar_nodes`, `fixed_size_cell_problems`), on
synthetic scans: the geometry it derives from the ROSMASTER's record (sensors.lidars[ydlidar_4ros]
notes, /scan row), the revolution's nodes at whatever phase the driver's /point_cloud has
them, which no source gives, and each cell judged against the ray cast at its node
(simulator spec §5 Acceptance bounds)."""

import importlib.util
import math

import numpy as np
import pytest

import conftest
import wirecheck

EXACT = 0.001          # the e2e check's EXACT_RANGE: the ROSMASTER records no lidar tolerance


@pytest.fixture(scope="module")
def check():
    """The e2e module, loaded under its own name without asking Docker (its skip mark)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(conftest, "docker_ok", lambda: False)
    mp.syspath_prepend(str(conftest.TESTS / "e2e"))
    try:
        spec = importlib.util.spec_from_file_location("e2e_test_robots_under_test",
                                                      conftest.TESTS / "e2e" / "test_robots.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        mp.undo()


@pytest.fixture
def rosmaster():
    iface = wirecheck.interface("rosmaster_x3_plus")
    lid = next(r for r in wirecheck.served(iface["sensors"]["lidars"]) if r["topic"] == "/scan")
    return iface, lid


def wall(a):
    """Ranges to a flat wall 2 m ahead of the lidar."""
    return 2.0 / np.cos(a)


def scene(geo, lid, phase, ranges=wall):
    """What the wire publishes, nodes at `phase` of their spacing from 0 rad: /scan's cells
    (each node of the revolution in cell ceil((a - angle_min) / angle_increment), the others
    inf) and /point_cloud's points in float32; and the ray cast `ranges`."""
    amin, amax = float(lid["angle_min"]), float(lid["angle_max"])
    inc, n = geo["angle_increment"], geo["cells"]
    step = 2 * math.pi / 2000             # 20 kHz / 10 Hz nodes a revolution
    k = np.arange(math.ceil(amin / step - phase), math.floor(amax / step - phase) + 1)
    nodes = (k + phase) * step
    got, points = np.full(n, np.inf), []
    for a, r in zip(nodes, ranges(nodes)):
        c = math.ceil((a - amin) / inc)
        if 0 <= c < n:
            got[c] = r
        if np.isfinite(r):
            points.append({"x": float(np.float32(r * math.cos(a))),
                           "y": float(np.float32(r * math.sin(a))), "z": 0.0})
    return got, points, nodes


def judge(check, geo, lid, got, points, ranges=wall, ignored=None):
    nodes = check.ydlidar_nodes(points, geo, lid)
    none = np.zeros(len(nodes), bool)
    return check.fixed_size_cell_problems(got, nodes, ranges(nodes),
                                          none if ignored is None else ignored, geo, lid, tol)


def tol(r):
    return EXACT


def test_the_derived_geometry_is_the_records(check, rosmaster):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    assert geo["angle_increment"] == pytest.approx(2 * math.pi / 2019, rel=1e-12)
    assert geo["cells"] == lid["samples"] == 954
    assert geo["time_increment"] == pytest.approx(5.0e-05, rel=1e-12)
    assert geo["scan_time"] == pytest.approx(0.09995, rel=1e-12)
    assert geo["spacing"] == pytest.approx(2 * math.pi / 2000, rel=1e-12)
    assert check.FIXED_SIZE_LIDARS == {"rosmaster_x3_plus"}


@pytest.mark.parametrize("phase", [0.0, 0.25, 0.5, 0.77])
def test_a_scan_of_the_records_geometry_passes_at_any_phase(check, rosmaster, phase):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    got, points, nodes = scene(geo, lid, phase)
    assert check.ydlidar_nodes(points, geo, lid) == pytest.approx(nodes, abs=1e-7)
    assert judge(check, geo, lid, got, points) == []


def test_nodes_not_evenly_spaced_are_refused(check, rosmaster):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    _, points, nodes = scene(geo, lid, 0.0)
    a = nodes[100] + 0.1 * geo["spacing"]
    points[100] = {"x": 2.0, "y": 2.0 * math.tan(a), "z": 0.0}
    assert check.ydlidar_nodes(points, geo, lid) is None
    assert check.ydlidar_nodes([], geo, lid) is None


def test_cells_that_differ_are_reported(check, rosmaster):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    got, points, nodes = scene(geo, lid, 0.0)
    c = int(np.nonzero(np.isfinite(got))[0][100])
    i = int(np.nonzero(np.ceil((nodes - lid["angle_min"]) / geo["angle_increment"]) == c)[0][0])

    def cells(bad):
        return [b[0] for b in bad]
    for wrong in (got[c] + 0.002, got[c] - 0.002, np.inf):    # 2 mm off, or no return
        off = got.copy()
        off[c] = wrong
        assert cells(judge(check, geo, lid, off, points)) == [c]

    def blind(a):                                     # the world has no return at its node
        return np.where(np.abs(a - nodes[i]) < 1e-5, np.inf, wall(a))
    assert cells(judge(check, geo, lid, got, points, blind)) == [c]
    ignored = np.zeros(len(nodes), bool)
    ignored[i] = True                                 # an ignore_array sector reports none
    assert cells(judge(check, geo, lid, got, points, ignored=ignored)) == [c]
    empty = int(np.nonzero(~np.isfinite(got))[0][-1])
    filled = got.copy()
    filled[empty] = 2.0                               # a return no node brought
    assert cells(judge(check, geo, lid, filled, points)) == [empty]
    # the scan put one cell along from its nodes
    assert len(judge(check, geo, lid, np.roll(got, 1), points)) > 100


@pytest.mark.parametrize("phase", [0.0, 0.5, 0.9])
def test_detail_inside_a_cell_is_what_its_node_sees(check, rosmaster, phase):
    """An edge, or a groove or ridge narrower than a cell (5 mm on a wall 2 m away), makes a
    cell nearer or farther than both its ends; the cell holds what its node sees there."""
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)

    def step_wall(a):
        return np.where(a < 0.3, 2.0 / np.cos(a), 3.0 / np.cos(a))

    def gap(a):           # nothing within range between -0.5 and -0.2 rad
        return np.where((a > -0.5) & (a < -0.2), np.inf, 2.0 / np.cos(a))

    def grooves(a):       # 4 mm deep, 1 mrad wide, every 7 mrad
        return 2.0 / np.cos(a) + np.where(np.mod(a + 0.0003, 0.007) < 0.001, 0.004, 0.0)

    for world in (step_wall, gap, grooves):
        got, points, _ = scene(geo, lid, phase, world)
        assert judge(check, geo, lid, got, points, world) == [], world.__name__
    # the check does see the grooves: a wire that smooths them away fails
    assert len(judge(check, geo, lid, scene(geo, lid, phase)[0], points, grooves)) > 50
