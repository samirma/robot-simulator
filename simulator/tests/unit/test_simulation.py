"""The simulation's start path, in-process with no port bound (spec §2.2): the six worktop
objects are part of the scene, staged by `start` at the first of the reference survey's
spots where they stand clear, with no robot involved; a scene with a worktop does not
start when their meshes are missing, and the refusal names `run.sh setup`; a worktop with
no clear spot starts without them."""

import copy
import time
from argparse import Namespace

import numpy as np
import pytest

import placement
import robot_model
import scenes
import simulation
import worktop_objects
from world import World


def make_sim(scene="test:1"):
    """A Simulation with its world and surfaces built the way `load()` builds them."""
    sim = simulation.Simulation(Namespace(engine="molmospaces", scene=scene, sim_port=0,
                                          mujoco=False))
    sim.world = World(scenes.load("molmospaces", scene), log=lambda m: None)
    bare = copy.copy(sim.world.data)
    facts = sim.world.scene.survey_facts(sim.world.model, bare)
    sim.surfaces = placement.SceneSurfaces(sim.world.model, bare, sim.world.scene.geomgroup,
                                           facts=facts)
    return sim


def test_start_stages_the_six_worktop_objects_with_no_robot(monkeypatch):
    if worktop_objects.missing_assets():
        pytest.skip("the worktop objects' models are missing (run.sh setup)")
    sim = make_sim()
    monkeypatch.setattr(simulation.robot_model, "load",
                        lambda robot: pytest.fail("staging loads no robot model"))
    sim._stage_worktop_objects(sim.surfaces.worktop)
    st = sim.world.scene_staging
    assert sorted(st.poses()) == sorted(worktop_objects.OBJECTS) and sim.world.robots == {}
    first = sim.surfaces.spots()[0]
    assert np.allclose(st.frame_pos[:2], first.xy) and st.yaw == first.yaw


def test_start_refuses_without_the_worktop_object_meshes(monkeypatch):
    sim = make_sim()
    monkeypatch.setattr(worktop_objects, "missing_assets", lambda: ["x"])
    with pytest.raises(SystemExit, match="run.sh setup"):
        sim._stage_worktop_objects(sim.surfaces.worktop)


def test_a_worktop_with_no_clear_spot_starts_without_objects(monkeypatch):
    sim = make_sim()
    logs = []
    monkeypatch.setattr(simulation, "log", logs.append)

    def nowhere(world, surfaces):
        raise placement.Refused("no spot on the worktop where the six worktop objects stand clear")

    monkeypatch.setattr(simulation.placement_mod, "stage_objects", nowhere)
    sim._stage_worktop_objects(sim.surfaces.worktop)
    assert sim.world.scene_staging is None
    assert any("no worktop objects staged" in line for line in logs)


def test_a_scene_with_no_worktop_has_no_objects(monkeypatch):
    sim = simulation.Simulation(Namespace(engine="molmospaces", scene="test:1", sim_port=0,
                                          mujoco=False))
    monkeypatch.setattr(simulation.placement_mod, "stage_objects",
                        lambda *a: pytest.fail("no worktop: nothing is staged"))
    monkeypatch.setattr(simulation.robot_model, "load",
                        lambda robot: pytest.fail("no worktop: nothing is loaded"))
    sim._stage_worktop_objects(None)


# ---------------------------------------------------------------- the window's camera

import math  # noqa: E402

import mujoco  # noqa: E402

import registry  # noqa: E402
from world import Instance  # noqa: E402

ARM = "rebot_b601_rs"
_SIMS = {}


def started(scene):
    """The simulation of `scene` as `start` leaves it, its six objects staged (built once
    per scene; the iTHOR house needs MolmoSpaces' assets)."""
    if scene not in _SIMS:
        if worktop_objects.missing_assets():
            pytest.skip("the worktop objects' models are missing (run.sh setup)")
        try:
            sim = make_sim(scene)
        except Exception as exc:     # the house is not installed
            pytest.skip(f"{scene} does not load here: {exc}")
        sim._stage_worktop_objects(sim.surfaces.worktop)
        _SIMS[scene] = sim
    return _SIMS[scene]


def same_view(a, b) -> bool:
    return (a.type == b.type and np.allclose(a.lookat, b.lookat, atol=1e-9)
            and abs(a.distance - b.distance) < 1e-9 and abs(a.azimuth - b.azimuth) < 1e-9
            and abs(a.elevation - b.elevation) < 1e-9)


def test_the_overview_looks_down_on_the_worktop_from_14_m():
    """Spec §2.2: the window opens on a free camera looking at the worktop's centroid on
    the floor from 14 m, azimuth 90 deg, elevation -70 deg (the `test` scene has no
    ceiling)."""
    sim = started("test:1")
    cam = simulation.overview_camera(sim)
    cx, cy = sim.surfaces.worktop.describe()["centroid"]
    assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
    assert np.allclose(cam.lookat, [cx, cy, sim.surfaces.floor_z])
    assert (cam.distance, cam.azimuth, cam.elevation) == (14.0, 90.0, -70.0)


def test_under_a_ceiling_the_overview_takes_the_clearest_fixed_direction():
    """Spec §2.2: where something hides the worktop from there (iTHOR rooms have ceilings)
    the camera looks at the worktop from the clearest of the fixed directions (elevations
    -70, -50, -35 deg; azimuths every 45 deg), as far back as it still sees it, at most
    14 m."""
    sim = started("ithor:1")
    wt = sim.surfaces.worktop
    cx, cy = wt.describe()["centroid"]
    above = (cx, cy, wt.z + 0.3)
    assert simulation._clear_distance(sim, above, 90.0, -70.0) < 14.0     # the ceiling
    cam = simulation.overview_camera(sim)
    assert np.allclose(cam.lookat, [cx, cy, wt.z + 0.05])
    assert cam.elevation in (-70.0, -50.0, -35.0)
    assert any(abs(math.remainder(cam.azimuth - (90.0 + 45.0 * k), 360.0)) < 1e-9
               for k in range(8))
    reach = {(el, az % 360.0): min(simulation._clear_distance(sim, above, az, el), 14.0)
             for el in (-70.0, -50.0, -35.0) for az in (90.0 + 45.0 * k for k in range(8))}
    best = max(reach.values())
    assert abs(reach[(cam.elevation, cam.azimuth % 360.0)] - best) < 1e-6
    assert 0.5 <= cam.distance <= min(best, 14.0)
    # from where it stands, nothing hides the worktop
    assert simulation._clear_distance(sim, cam.lookat, cam.azimuth, cam.elevation) >= cam.distance


def test_a_scene_with_no_worktop_is_framed_whole():
    sim = make_sim("test:1")
    sim.surfaces.worktop = None
    cam = simulation.overview_camera(sim)
    m = sim.world.model
    assert np.allclose(cam.lookat, m.stat.center)
    assert abs(cam.distance - 1.5 * float(m.stat.extent)) < 1e-9
    assert (cam.azimuth, cam.elevation) == (90.0, -70.0)


@pytest.mark.parametrize("scene", ["test:1", "ithor:1"])
def test_a_spawn_reloading_the_model_keeps_the_users_camera(scene):
    """Spec §2.2: only the opening view is set; a spawn reloading the model keeps the
    camera where the user left it. The window resets its camera to MuJoCo's default after
    each load: the keeper puts the overview back after the first and the user's view back
    after a reload, and leaves a camera the user moved alone."""
    sim = started(scene)
    w = sim.world
    opening = simulation.overview_camera(sim)
    keeper = simulation.CameraKeeper(opening, now=0.0)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(w.model, cam)            # the window's reset of the load
    keeper.settle(w.model, cam, now=1.0)
    assert same_view(cam, opening)
    # the user looks elsewhere; the keeper leaves the view alone
    cam.lookat[:] = [0.3, -0.2, 0.9]
    cam.distance, cam.azimuth, cam.elevation = 2.5, 33.0, -20.0
    user = simulation.sensors.free_camera(cam.lookat, cam.distance, cam.azimuth, cam.elevation)
    keeper.settle(w.model, cam, now=2.0)
    assert same_view(cam, user)
    # a spawn reloads the model: the arm joins the world, the window resets its camera
    rm = robot_model.load(registry.get(ARM))
    pl = placement.place(w, sim.surfaces, rm, "worktop", False, ARM + "/")
    keeper.reloading(cam, now=30.0)
    w.add(Instance(ARM, rm, ARM + "/", "worktop", pl.xyz, pl.yaw), staging=pl.staging)
    try:
        mujoco.mjv_defaultFreeCamera(w.model, cam)
        assert not same_view(cam, user)
        keeper.settle(w.model, cam, now=31.0)
        assert same_view(cam, user)
        # only for a while after the load: later the window's camera is the user's own
        mujoco.mjv_defaultFreeCamera(w.model, cam)
        keeper.settle(w.model, cam, now=30.0 + simulation.CAMERA_WATCH_S + 1.0)
        assert not same_view(cam, user)
    finally:
        w.remove(ARM)


@pytest.mark.parametrize("scene", ["test:1"])
def test_the_rebot_fits_at_the_staging_spot(scene):
    """Spec §2.3: the reBot Arm B601-RS fits at the staging spot of `test` (that of ithor:1
    is integration/test_default_scenes.py): it stands among the scene's six objects, which
    stay where the scene staged them, and nothing more is cleared."""
    sim = started(scene)
    w = sim.world
    st = w.scene_staging
    assert st is not None
    pl = placement.place(w, sim.surfaces, robot_model.load(registry.get(ARM)), "worktop",
                         False, ARM + "/")
    assert pl.at_scene_objects and pl.staging is None
    assert np.allclose(pl.xyz[:2], st.frame_pos[:2]) and abs(pl.yaw - st.yaw) < 1e-12


# ---------------------------------------------------------------- sites are not drawn

def _red_pixels(rgb) -> int:
    rgb = rgb.astype(int)
    return int(((rgb[..., 0] > 180) & (rgb[..., 1] < 60) & (rgb[..., 2] < 60)).sum())


def test_camera_renders_draw_no_site():
    """Sites are markers, not surfaces (a THOR object's red ReceptacleCollider box, a sensor
    frame): no offscreen render -- a robot camera's frame or a control-port picture -- draws
    a site of any group, as MolmoSpaces' own renderers draw none. A red box site of each of
    the six site groups stands in front of the viewpoint; nothing red reaches the image, while
    the same render with the site groups switched on shows it."""
    import sensors

    spec = mujoco.MjSpec.from_string(scenes.TEST_SCENE_XML)
    for g in range(6):
        spec.worldbody.add_site(name=f"marker_{g}", group=g, type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[0.0, 0.2 * g - 0.5, 1.6], size=[0.08, 0.08, 0.08],
                                rgba=[1, 0, 0, 1])
    w = World(scenes.Scene("molmospaces", "test", "1", spec), log=lambda m: None)
    pool = sensors.RenderPool(w, threads=1, max_size=(320, 240))
    try:
        for t in pool.threads:
            assert list(t.opt.sitegroup) == [0] * 6
        view = {"pos": [2.0, 0.0, 1.6], "target": [0.0, 0.0, 1.6]}
        out = pool.render_sync(sensors.RenderJob(camera=view, width=320, height=240))
        assert _red_pixels(out["rgb"]) == 0
        pool.threads[0].opt.sitegroup[:] = 1          # the same render, sites drawn
        out = pool.render_sync(sensors.RenderJob(camera=view, width=320, height=240))
        assert _red_pixels(out["rgb"]) > 500
    finally:
        pool.close()


def test_the_window_draws_no_site(monkeypatch):
    """The MuJoCo window (--mujoco) hides every site group as the offscreen renders do."""
    import contextlib
    import types

    sim = make_sim("test:1")
    handles = []

    def launch_passive(model, data):
        h = types.SimpleNamespace(opt=mujoco.MjvOption(), cam=mujoco.MjvCamera(),
                                  lock=contextlib.nullcontext, is_running=lambda: False,
                                  close=lambda: None, sync=lambda: None)
        assert list(h.opt.sitegroup) != [0] * 6       # MuJoCo draws sites 0-2 by default
        handles.append(h)
        return h

    monkeypatch.setattr(mujoco, "viewer", types.SimpleNamespace(launch_passive=launch_passive),
                        raising=False)
    sim.shutdown_event.set()                           # the window closes at once
    simulation.run_viewer(sim)
    (h,) = handles
    assert list(h.opt.sitegroup) == [0] * 6


# ---------------------------------------------------------------- what a frame leaves out

CULL_XML = """
<mujoco>
  <visual><quality shadowsize="2048"/></visual>
  <asset>
    <mesh name="tet" vertex="0 0 0  0.2 0 0  0 0.2 0  0 0 0.2"/>
    <material name="ground" rgba="0.7 0.7 0.7 1"/>
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="true" pos="0 0 5" dir="1 0 -1"/>
    <geom name="ground" type="box" size="5 5 0.05" pos="0 0 -0.05" material="ground"/>
    <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="40"/>
    <geom name="seen" type="mesh" mesh="tet" pos="0.1 0 0.3" rgba="0.2 0.4 0.8 1"/>
    <geom name="caster" type="mesh" mesh="tet" pos="-1.6 0 1.2" rgba="0.8 0.2 0.2 1"/>
    <geom name="hidden" type="mesh" mesh="tet" pos="3 0 0.3" rgba="0.2 0.8 0.2 1"/>
  </worldbody>
</mujoco>
"""


def _cull_world(xml=CULL_XML):
    spec = mujoco.MjSpec.from_string(xml)
    w = World(scenes.Scene("molmospaces", "test", "1", spec, geomgroup=(1, 1, 1, 0, 0, 0)),
              log=lambda m: None)
    mujoco.mj_forward(w.model, w.data)
    return w


def _kept(pool, model):
    th = pool.threads[0]
    return {model.geom(th.scn.geoms[i].objid).name for i in range(th.scn.ngeom)}


def test_a_frame_leaves_out_only_the_meshes_it_cannot_show():
    """sensors.GeomCull: a camera frame leaves out the meshes wholly outside its view
    frustum that cast no shadow into it (`hidden`, beside the view, its shadow falling away
    from it), and is the same, pixel for pixel, as the frame of the whole scene, as is the
    frame rendered in a buffer larger than itself (a shared pool's). A mesh outside the
    frustum whose shadow falls in view (`caster`) stays."""
    import sensors

    w = _cull_world()
    view = {"camera": "cam"}
    pools = [sensors.RenderPool(w, threads=1, max_size=(320, 240), cull=c) for c in (True, False)]
    pools.append(sensors.RenderPool(w, threads=1, max_size=(640, 480), cull=True))
    try:
        out = [p.render_sync(sensors.RenderJob(view, 320, 240, rgb=True, depth=True))
               for p in pools]
        assert _kept(pools[0], w.model) == {"ground", "seen", "caster"}
        assert _kept(pools[1], w.model) == {"ground", "seen", "caster", "hidden"}
        for o in out[1:]:
            assert np.array_equal(o["rgb"], out[0]["rgb"])
            assert np.array_equal(o["depth"], out[0]["depth"])
        # the caster's shadow is in the frame: without it the ground there is lit
        gone = _cull_world(CULL_XML.replace('pos="-1.6 0 1.2"', 'pos="-1.6 0 -3"'))
        p = sensors.RenderPool(gone, threads=1, max_size=(320, 240), cull=False)
        try:
            lit = p.render_sync(sensors.RenderJob(view, 320, 240))["rgb"]
        finally:
            p.close()
        assert int(lit.astype(int).sum()) > int(out[0]["rgb"].astype(int).sum())
    finally:
        for p in pools:
            p.close()


def test_a_reflective_geom_leaves_nothing_out():
    """A reflection shows what lies outside the frustum: with a reflective geom in the
    scene, a frame leaves nothing out."""
    import sensors

    w = _cull_world(CULL_XML.replace('rgba="0.7 0.7 0.7 1"', 'rgba="0.7 0.7 0.7 1" reflectance="0.3"'))
    assert w.model.mat_reflectance.max() == np.float32(0.3)
    pool = sensors.RenderPool(w, threads=1, max_size=(320, 240), cull=True)
    try:
        pool.render_sync(sensors.RenderJob({"camera": "cam"}, 320, 240))
        assert _kept(pool, w.model) == {"ground", "seen", "caster", "hidden"}
    finally:
        pool.close()


class _Conn:
    """A control-port connection that keeps what it is sent."""

    def __init__(self):
        import threading

        self.closed = threading.Event()
        self.subs = {}
        self.wire_of = None
        self.instance = None
        self.samples = []

    def send(self, header, payload=None, sub=None):
        self.samples.append((header, payload))


def test_streams_of_one_camera_share_its_renders():
    """Camera streams of one camera geometry, size and rate share a render group: the
    D405's colour stream (rgb and depth) and its depth stream (camera_depth_optical_frame,
    the same lens in the model) get the same frames, stamp for stamp, each with its own
    parts; a stream of another size renders on its own; the camera streams' contexts are
    built for the renders in flight, not for each stream; a group ends with its last
    member."""
    import threading

    sim = make_sim()
    w = sim.world
    rm = robot_model.load(registry.get(ARM))
    pl = placement.place(w, sim.surfaces, rm, "worktop", False, ARM + "/")
    w.add(Instance(ARM, rm, ARM + "/", "worktop", pl.xyz, pl.yaw), staging=pl.staging)
    conn = _Conn()
    sim.conns[0] = conn
    ask = dict(robot=ARM, stream="camera", rate=30.0, width=64, height=36)
    color = sim.op_subscribe(conn, dict(ask, camera="camera_color_optical_frame", rgb=True,
                                        depth=True), None)["sub"]
    depth = sim.op_subscribe(conn, dict(ask, camera="camera_depth_optical_frame", rgb=False,
                                        depth=True), None)["sub"]
    other = sim.op_subscribe(conn, dict(ask, camera="camera_depth_optical_frame", rgb=False,
                                        depth=True, width=32, height=18), None)["sub"]
    assert len(sim.camera_groups) == 2
    sampler = threading.Thread(target=sim._sampler, daemon=True)
    sampler.start()
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not all(
                sum(h["sub"] == s for h, _ in conn.samples) >= 5 for s in (color, depth, other)):
            time.sleep(0.05)
    finally:
        sim.shutdown_event.set()
        sampler.join(2.0)
    frames = {s: {h["stamp"]: (h, p) for h, p in conn.samples if h["sub"] == s}
              for s in (color, depth, other)}
    assert all(len(f) >= 5 for f in frames.values())
    assert frames[color].keys() == frames[depth].keys()
    n = 64 * 36
    for stamp, (h, p) in frames[depth].items():
        hc, pc = frames[color][stamp]
        assert (hc["rgb"], hc["depth"], h["rgb"], h["depth"]) == (True, True, False, True)
        assert len(pc) == n * 3 + n * 4 and p == pc[n * 3:]
    assert all(len(p) == 32 * 18 * 4 for _, p in frames[other].values())
    assert sim.camera_renders.contexts() <= 2 * simulation.CAMERA_RENDERS_IN_FLIGHT
    for s in (color, depth, other):
        sim.op_unsubscribe(conn, {"sub": s}, None)
    assert sim.camera_groups == {} and conn.subs == {}
    sim.camera_renders.close()
