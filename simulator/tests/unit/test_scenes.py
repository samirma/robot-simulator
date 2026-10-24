"""--scene: one form on every engine; sources and ranges refused with their message."""

import mujoco
import pytest

import scenes


@pytest.mark.parametrize("engine,default", [("molmospaces", ("ithor", "1")),
                                            ("robocasa", ("robocasa", "1-1"))])
def test_defaults(engine, default):
    assert scenes.parse(engine, None) == default


def test_sources_per_engine():
    assert scenes.parse("molmospaces", "procthor:12") == ("procthor", "12")
    assert scenes.parse("robocasa", "robocasa:60-60") == ("robocasa", "60-60")
    for e in ("molmospaces", "robocasa"):
        assert scenes.parse(e, "test:1") == ("test", "1")


def test_other_engines_source_is_refused_naming_that_engine():
    with pytest.raises(scenes.SceneError, match="it is on robocasa"):
        scenes.parse("molmospaces", "robocasa:1-1")
    with pytest.raises(scenes.SceneError, match="it is on molmospaces"):
        scenes.parse("robocasa", "ithor:1")


@pytest.mark.parametrize("text,msg", [("robocasa:61-1", "layout 61 out of range 1-60"),
                                      ("robocasa:1-0", "style 0 out of range 1-60"),
                                      ("robocasa:1", "<layout>-<style>"),
                                      ("robocasa:a-b", "layout 1-60, style 1-60"),
                                      ("ithor:x", "1-12 kitchens, 201-212"),
                                      ("test:2", "range 1-1"),
                                      ("nosuch:1", "unknown source"),
                                      ("ithor", "<source>:<id>")])
def test_refusals(text, msg):
    engine = "molmospaces" if not text.startswith("robocasa") else "robocasa"
    with pytest.raises(scenes.SceneError) as exc:
        scenes.parse(engine, text)
    assert msg in str(exc.value)


def test_test_scene_is_one_mjcf_with_a_worktop():
    spec = mujoco.MjSpec.from_string(scenes.TEST_SCENE_XML)
    m = spec.compile()
    assert m.nbody == 2 and m.nlight == 1
    top = m.geom("worktop_top")
    assert abs((m.body("worktop").pos[2] + top.pos[2] + top.size[2]) - scenes.TEST_WORKTOP_TOP) < 1e-9


def test_help_lists_sources_and_default():
    assert "ithor:<n>" in scenes.help_text("molmospaces")
    assert "default: robocasa:1-1" in scenes.help_text("robocasa")


def test_frictionless_scene_hinges_and_slides_are_held():
    """A door leaf whose hinge axis is tilted by microradians stays put: frictionless hinge and slide
    joints get housegen's default frictionloss, joints with their own friction keep it."""
    spec = mujoco.MjSpec.from_string("""
    <mujoco><worldbody>
      <body name="leaf" pos="0 0 1"><joint name="hinge" type="hinge" axis="0 0.000006 1" damping="0.1"/>
        <geom type="box" size="0.5 0.02 1" pos="0.5 0 0" mass="70"/></body>
      <body name="drawer" pos="2 0 1"><joint name="slide" type="slide" axis="1 0 0" frictionloss="1.2"/>
        <geom type="box" size="0.2 0.2 0.1" mass="2"/></body>
      <body name="box" pos="4 0 1"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    </worldbody></mujoco>""")
    scenes.hold_articulations(spec)
    by = {j.name: j for j in spec.joints}
    assert by["hinge"].frictionloss == scenes.SCENE_JOINT_FRICTIONLOSS
    assert by["slide"].frictionloss == 1.2
    m = spec.compile()
    d = mujoco.MjData(m)
    for _ in range(int(30 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert abs(d.qpos[m.jnt_qposadr[m.joint("hinge").id]]) < 1e-4
