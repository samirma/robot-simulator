"""What the scene-parity check (`integration/test_reference_parity.py`) reads off a compiled
scene, and the one way both sides draw it: the reference's scene (`ref_driver.py`) and the
one `start` builds (`our_scene.py`) go through these same functions, in the same engine
venv, as compiled -- before any physics step -- so a difference in a render is a
difference in the scene. The six worktop objects are the engines' own on this project's
side and the reference's on its side (spec §2.3), so the scenes are compared with them left
out on both sides (spec §5) and the objects by their poses alone.

Stdlib, NumPy and MuJoCo only: `ref_driver.py` imports it with this project's own modules
off the import path.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

WIDTH, HEIGHT = 640, 480
#: the geom groups each engine's scenes show (RoboCasa hides its collision hulls, group 0)
GEOMGROUP = {"molmospaces": (1, 1, 1, 0, 0, 0), "robocasa": (0, 1, 1, 0, 0, 0)}
#: free-camera viewpoints (lookat, distance, azimuth, elevation) on each default scene:
#: the worktop from two sides and from above
VIEWS = {
    "molmospaces": [((-0.38, 0.22, 1.10), 1.2, 30.0, -35.0),
                    ((-0.38, 0.22, 1.10), 2.5, 210.0, -25.0),
                    ((-0.06, 0.0, 1.10), 1.3, 0.0, -65.0)],
    "robocasa": [((2.23, -0.20, 0.92), 1.2, 60.0, -35.0),
                 ((2.23, -0.20, 0.92), 2.5, 240.0, -25.0),
                 ((2.23, -0.33, 0.92), 1.3, 90.0, -65.0)],
}
#: the six worktop objects are top-level bodies `task_<object>` on both sides (this
#: project's `worktop_objects.BODIES`, the reference's task bodies), and everything of
#: theirs -- the bodies inside them, their meshes, materials, textures -- is named `task_...`
PREFIX = "task_"


def _names(model, kind, count) -> list:
    return sorted(n for n in (mujoco.mj_id2name(model, kind, i) or "" for i in range(count))
                  if not n.startswith(PREFIX))


def objects(model, data) -> dict:
    """The six worktop objects' poses: {object: {pos, quat}} of each top-level `task_` body."""
    out = {}
    for b in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if model.body_parentid[b] == 0 and name.startswith(PREFIX):
            out[name[len(PREFIX):]] = {"pos": data.xpos[b].tolist(), "quat": data.xquat[b].tolist()}
    return out


def _delete(spec, element) -> None:
    """Remove an element from a spec on either engine's MuJoCo (4.2 and 3.3)."""
    if hasattr(spec, "delete"):
        spec.delete(element)
    elif isinstance(element, mujoco.MjsBody) and hasattr(spec, "detach_body"):
        spec.detach_body(element)
    else:
        element.delete()


def without_objects(spec):
    """A copy of the spec with the six worktop objects left out -- their bodies and every
    asset named for them -- compiled and forwarded, nothing stepped: (model, data)."""
    spec = spec.copy()
    for body in list(spec.worldbody.bodies):
        if (body.name or "").startswith(PREFIX):
            _delete(spec, body)
    for kind in ("meshes", "materials", "textures"):
        for el in list(getattr(spec, kind)):
            if (el.name or "").startswith(PREFIX):
                try:
                    _delete(spec, el)
                except Exception:
                    pass  # MuJoCo 3.3: an unused asset may stay (its name is left out below)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def describe(model, data) -> dict:
    """Counts, the sorted body, geom and mesh names and every named body's position, the
    six worktop objects' (`task_...`) left out: read off `without_objects`."""
    names = _names(model, mujoco.mjtObj.mjOBJ_MESH, model.nmesh)
    return {"counts": {"nbody": model.nbody, "ngeom": model.ngeom, "nmesh": len(names),
                       "nlight": model.nlight},
            "bodies": _names(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody),
            "geoms": _names(model, mujoco.mjtObj.mjOBJ_GEOM, model.ngeom),
            "meshes": names,
            "positions": {model.body(i).name: data.xpos[i].tolist() for i in range(model.nbody)
                          if model.body(i).name and not model.body(i).name.startswith(PREFIX)}}


def scene(spec, model, data, engine: str, views: Path | None) -> dict:
    """What the scene-parity check compares of a staged scene: `describe` and, with
    `views`, the renders of the scene with the six objects left out (`without_objects`), and
    the six objects' poses off the staged scene itself."""
    bare, bare_data = without_objects(spec)
    out = describe(bare, bare_data)
    out["objects"] = objects(model, data)
    if views is not None:
        out["views"] = render(bare, bare_data, engine, views)
    return out


def render(model, data, engine: str, out: Path) -> list:
    """Each of the engine's `VIEWS` as raw RGB, saved as `out/view<i>.npy`; the paths."""
    out.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    opt = mujoco.MjvOption()
    for i, g in enumerate(GEOMGROUP[engine]):
        opt.geomgroup[i] = g
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    paths = []
    try:
        for i, (lookat, distance, azimuth, elevation) in enumerate(VIEWS[engine]):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
            renderer.update_scene(data, camera=cam, scene_option=opt)
            path = out / f"view{i}.npy"
            np.save(path, renderer.render())
            paths.append(str(path))
    finally:
        renderer.close()
    return paths
