"""The judging half of the end-to-end lidar check for a lidar on the YDLidar SDK's fixed-size
path (e2e/test_robots.py `ydlidar_fixed_size`, `fixed_size_cell_problems`), on synthetic
scans: the geometry it derives from the ROSMASTER's record (sensors.lidars[ydlidar_4ros]
notes, /scan row), and each cell judged against the ray cast at its two ends whatever the
phase of the revolution's nodes, which no source gives (simulator spec §5 Acceptance
bounds)."""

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
    """What the wire publishes (each node of the revolution in cell ceil((a - angle_min) /
    angle_increment), the others inf) and the ray cast at each cell's two ends, nodes at
    `phase` of their spacing from 0 rad."""
    amin, amax = float(lid["angle_min"]), float(lid["angle_max"])
    inc, n = geo["angle_increment"], geo["cells"]
    step = 2 * math.pi / 2000             # 20 kHz / 10 Hz nodes a revolution
    k = np.arange(math.ceil(amin / step - phase), math.floor(amax / step - phase) + 1)
    nodes = (k + phase) * step
    got = np.full(n, np.inf)
    for a, r in zip(nodes, ranges(nodes)):
        c = math.ceil((a - amin) / inc)
        if 0 <= c < n:
            got[c] = r
    ends = ranges(amin + inc * np.arange(-1, n))
    return got, ends


def tol(r):
    return EXACT


def test_the_derived_geometry_is_the_records(check, rosmaster):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    assert geo["angle_increment"] == pytest.approx(2 * math.pi / 2019, rel=1e-12)
    assert geo["cells"] == lid["samples"] == 954
    assert geo["time_increment"] == pytest.approx(5.0e-05, rel=1e-12)
    assert geo["scan_time"] == pytest.approx(0.09995, rel=1e-12)
    # nodes 1/2000 turn apart fill 944 of the cells at least: 10 may stay empty
    assert geo["empty"] == 10
    assert check.FIXED_SIZE_LIDARS == {"rosmaster_x3_plus"}


@pytest.mark.parametrize("phase", [0.0, 0.25, 0.5, 0.77])
def test_a_scan_of_the_records_geometry_passes_at_any_phase(check, rosmaster, phase):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    got, ends = scene(geo, lid, phase)
    bad, holes = check.fixed_size_cell_problems(got, ends, np.zeros(len(got), bool), tol)
    assert bad == []
    assert 9 <= len(holes) <= geo["empty"]
    assert 0 in holes                    # only a node exactly at angle_min reaches cell 0


def test_cells_that_differ_are_reported(check, rosmaster):
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)
    none = np.zeros(geo["cells"], bool)
    got, ends = scene(geo, lid, 0.0)
    c = int(np.nonzero(np.isfinite(got))[0][100])
    off = got.copy()
    off[c] += 0.01                                    # 1 cm off: outside its ends' ranges
    assert [b[0] for b in check.fixed_size_cell_problems(off, ends, none, tol)[0]] == [c]
    blind = ends.copy()
    blind[c:c + 2] = np.inf                           # the world has no return at its ends
    assert [b[0] for b in check.fixed_size_cell_problems(got, blind, none, tol)[0]] == [c]
    ignored = none.copy()
    ignored[c] = True                                 # an ignore_array sector reports none
    assert [b[0] for b in check.fixed_size_cell_problems(got, ends, ignored, tol)[0]] == [c]
    gaps = got.copy()
    gaps[200:220] = np.inf                            # more empty cells than nodes leave
    bad, holes = check.fixed_size_cell_problems(gaps, ends, none, tol)
    assert bad == [] and len(holes) > geo["empty"]


@pytest.mark.parametrize("phase", [0.0, 0.5, 0.9])
def test_an_edge_inside_a_cell_allows_either_side(check, rosmaster, phase):
    """A cell whose ends see different surfaces holds whichever its node sees, and one whose
    other end sees nothing holds the surface its node sees, or none."""
    iface, lid = rosmaster
    geo = check.ydlidar_fixed_size(iface, lid)

    def step_wall(a):
        return np.where(a < 0.3, 2.0 / np.cos(a), 3.0 / np.cos(a))

    def gap(a):           # nothing within range between -0.5 and -0.2 rad
        return np.where((a > -0.5) & (a < -0.2), np.inf, 2.0 / np.cos(a))

    for world in (step_wall, gap):
        got, ends = scene(geo, lid, phase, world)
        bad, _ = check.fixed_size_cell_problems(got, ends, np.zeros(len(got), bool), tol)
        assert bad == [], world.__name__
