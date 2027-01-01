"""The task sets of `--objects` (spec §2.2, §2.3 *Task sets*): the objects of one RoboCasa
task staged in place of the six, and nothing changed without the flag."""

import hashlib
import os
import re
import subprocess
import sys
from argparse import Namespace

import mujoco
import numpy as np
import pytest

import placement
import registry
import robot_model
import scenes
import simulation
import worktop_objects as wo
from conftest import SIM
from world import World

TABLES = ("OBJECTS", "BODIES", "REF_POSES", "OBJECT_POSES", "INSIDE", "MODELS", "CLEAR_RADIUS")
SETS = sorted(wo.TASK_SETS)

needs_models = pytest.mark.skipif(
    wo.engine() != "robocasa" or not all(
        (wo.assets_root("robocasa") / m["path"]).is_file()
        for t in wo.TASK_SETS.values() for m in t["models"]["robocasa"].values()),
    reason="needs RoboCasa's python and its Lightwheel models (robocasa/run.sh setup)")


@pytest.fixture(autouse=True)
def six_again():
    yield
    wo.set_objects(None)


def test_the_sets_are_the_specifications():
    text = (SIM / "high_level_spec.md").read_text().split("* **Task sets.**", 1)[1]
    rows = re.findall(r"^  \| `([\w-]+)` \| (\w+) \| `(\w+)` \| (\d+) g \|", text, re.M)
    ours = [(name, n, m["path"].split("/")[-2], str(round(1000 * m["mass"])))
            for name, t in wo.TASK_SETS.items() for n, m in t["models"]["robocasa"].items()]
    assert rows == ours


@pytest.mark.parametrize("name", SETS)
def test_a_set_takes_the_place_of_the_six_and_gives_it_back(name):
    six = {k: getattr(wo, k) for k in TABLES}
    wo.set_objects(name)
    assert list(wo.OBJECTS) == list(wo.TASK_SETS[name]["poses"])
    assert wo.BODIES == {n: f"task_{n}" for n in wo.OBJECTS}
    assert set(wo.MODELS) == {"robocasa"} and set(wo.MODELS["robocasa"]) == set(wo.OBJECTS)
    placed = wo.poses(*wo.frame_of((1.0, 2.0), 0.9, 0.0))
    for n, (pos, _) in placed.items():
        floor = wo.TASK_SETS[name]["inside"].get(n, (None, 0.0))[1]
        assert abs(pos[2] - (0.9 + wo.LIFT + floor)) < 1e-12
        assert np.allclose(pos[:2], np.add([1.0, 2.0], wo.REF_POSES[n][:2]))
    for other in SETS:                      # one set after another, then the six
        wo.set_objects(other)
    wo.set_objects(None)
    assert all(getattr(wo, k) is v for k, v in six.items())


def test_an_unknown_set_is_refused():
    with pytest.raises(ValueError, match="mustard-scale"):
        wo.set_objects("fruit")


def test_missing_models_of_a_set_are_refused_by_name(monkeypatch, tmp_path):
    monkeypatch.setenv("ROBOCASA_ASSETS_DIR", str(tmp_path))
    wo.set_objects("mustard-scale")
    assert [p.split("/")[-2] for p in wo.missing_assets("robocasa")] == \
        ["Mustard008", "DigitalScale002", "Mayonnaise003"]


@pytest.mark.parametrize("args, words", [
    (["--engine", "robocasa", "--objects", "fruit"], ["--objects", "mustard-scale"]),
    (["--engine", "molmospaces", "--objects", "mustard-scale"], ["--objects", "--engine robocasa"]),
])
def test_start_refuses_before_anything_loads(monkeypatch, capsys, args, words):
    monkeypatch.setattr(simulation, "Simulation", lambda a: pytest.fail("nothing is loaded"))
    try:
        code = simulation.main(args)
    except SystemExit as exc:               # argparse
        code = exc.code
    err = capsys.readouterr().err
    assert code == 2 and all(w in err for w in words), err


@pytest.mark.parametrize("engine", ["molmospaces", "robocasa"])
@pytest.mark.parametrize("flag", [["--objects", ""], ["--objects="]])
def test_an_empty_name_is_refused_not_taken_for_the_six(engine, flag):
    """`--objects "$UNSET"` in a script: through the engines' shared start command."""
    out = subprocess.run(
        ["bash", "-c", 'set -euo pipefail; source "$SHARED_ROOT/engine_common.sh"; '
         'ensure_setup() { :; }; PY="$1"; shift; start_simulation "$@"', "start",
         sys.executable, *flag, "--sim-port", "1"],
        env={**os.environ, "SHARED_ROOT": str(SIM / "shared"),
             "ENGINE_ROOT": str(SIM / engine), "ENGINE_NAME": engine,
             "VENV_DIR": "unused"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert out.returncode == 2 and "--objects" in out.stdout and SETS[0] in out.stdout, out.stdout


def test_a_set_that_cannot_be_staged_is_refused_not_left_out(monkeypatch):
    sim = simulation.Simulation(Namespace(engine="robocasa", scene="test:1", sim_port=0,
                                          mujoco=False, objects="mustard-scale"))
    with pytest.raises(SystemExit, match="mustard-scale: the scene has no worktop"):
        sim._stage_worktop_objects(None)

    def nowhere(world, surfaces):
        raise placement.Refused("no spot")

    monkeypatch.setattr(simulation.placement_mod, "stage_objects", nowhere)
    sim.world = sim.surfaces = None
    with pytest.raises(SystemExit, match="mustard-scale cannot be staged: no spot"):
        sim._stage_worktop_objects(object())


# ------------------------------------------------------------ with the engine's models


def staged(name):
    wo.set_objects(name)
    world = World(scenes.load("robocasa", "test:1"), log=lambda m: None)
    facts = world.scene.survey_facts(world.model, world.data)
    surfaces = placement.SceneSurfaces(world.model, world.data, world.scene.geomgroup, facts=facts)
    world.stage_scene(placement.stage_objects(world, surfaces))
    return world, surfaces


def files(name):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest()
            for n in wo.TASK_SETS[name]["poses"]
            for p in sorted(wo.model_path(n, "robocasa").parent.rglob("*")) if p.is_file()}


@needs_models
@pytest.mark.parametrize("name", SETS)
def test_a_staged_set_has_its_masses_and_opaque_copies_and_comes_to_rest(name):
    wo.set_objects(name)
    before = files(name)
    world, surfaces = staged(name)
    m, d = world.model, world.data
    bodies = wo.staged_bodies(m)
    assert set(bodies.values()) == set(wo.OBJECTS)
    for n, model in wo.MODELS["robocasa"].items():
        assert abs(m.body_subtreemass[m.body(wo.BODIES[n]).id] - model["mass"]) < 1e-6 * model["mass"] + 1e-9
        drawn = [g for g in range(m.ngeom) if bodies.get(int(m.geom_bodyid[g])) == n
                 and m.geom_group[g] == 1 and m.geom_matid[g] >= 0]
        assert drawn and all(m.mat_rgba[m.geom_matid[g]][3] == 1.0 for g in drawn), n
    arm = robot_model.load(registry.get("rebot_b601_rs"))
    assert placement.place(world, surfaces, arm, "worktop", False, "rebot_b601_rs/").at_scene_objects
    mujoco.mj_step(m, d, int(2 / m.opt.timestep))
    at = {n: d.body(wo.BODIES[n]).xpos.copy() for n in wo.OBJECTS}
    mujoco.mj_step(m, d, int(3 / m.opt.timestep))
    for n in wo.OBJECTS:
        assert np.linalg.norm(d.body(wo.BODIES[n]).xpos - at[n]) < 0.001, n
    assert files(name) == before


@needs_models
@pytest.mark.parametrize("pose", [(0.16, -0.32, 0.0), (0.31, -0.200, 0.0)],
                         ids=["beside", "across the wall"])
def test_an_object_inside_another_has_to_be_over_its_floor(monkeypatch, pose):
    name = "marshmallow-box"
    task = wo.TASK_SETS[name]
    monkeypatch.setitem(wo.TASK_SETS, name, {**task, "poses": {**task["poses"], "drumstick": pose}})
    with pytest.raises(placement.Refused, match="4 worktop objects"):
        staged(name)


def along_its_box(world):
    """Of the drumstick in its box: the free distance (m) to the long wall farther from
    empty_box and to the one nearer to it, and its highest point above the box's underside."""
    m, d = world.model, world.data
    bodies = wo.staged_bodies(m)
    box = m.body(wo.BODIES["drumstick_box"]).id
    turn, origin = d.xmat[box].reshape(3, 3), d.xpos[box]

    def colliders(name):
        """{geom: its corners in the box's frame, whose x is along the long walls}"""
        out = {}
        for g in range(m.ngeom):
            if bodies.get(int(m.geom_bodyid[g])) == name and m.geom_contype[g]:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]].astype(float)
                out[g] = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - origin) @ turn
        return out

    drumstick = colliders("drumstick")
    empty = ((d.body(wo.BODIES["empty_box"]).xpos - origin) @ turn)[1]
    room = {"far": [], "near": []}
    for g, corners in colliders("drumstick_box").items():
        across = corners[:, 1] * np.sign(empty)
        if np.abs(across).min() > 0.05:     # a long wall's: the floor reaches further in
            room["near" if across[0] > 0 else "far"] += [
                mujoco.mj_geomDistance(m, d, h, g, 1.0, None) for h in drumstick]
    return min(room["far"]), min(room["near"]), max(c[:, 2].max() for c in drumstick.values())


@needs_models
def test_the_drumstick_lies_flat_with_room_to_both_long_walls():
    world, _ = staged("marshmallow-box")
    for moment, seconds in (("as staged", 0), ("at rest", 5)):
        mujoco.mj_step(world.model, world.data, round(seconds / world.model.opt.timestep))
        mujoco.mj_forward(world.model, world.data)
        far, near, height = along_its_box(world)
        assert 0.018 <= far <= 0.022, (moment, far)
        assert near >= 0.044, (moment, near)
        assert height <= 0.050, (moment, height)
