"""Rendering and sampling: the simulation's cameras, lidars, joint and pose readings.

All rendering happens here, in the simulation process (spec §2.2). A small pool of render
threads, each with its own offscreen OpenGL context and MuJoCo render context, renders
robot cameras for their wires and scene views for the control port. The scene is copied
into the thread's `MjvScene` under the world lock; the GPU work happens outside it.

Samples are stamped with the wall-clock time at which the simulation state was read
(their acquisition time), never with the time they are sent.
"""

from __future__ import annotations

import io
import math
import queue
import threading
from dataclasses import dataclass

import mujoco
import numpy as np

import mjutil

MAX_GEOM = 20000
# Largest near clipping plane of a model (robot) camera, metres. MuJoCo puts the near plane
# at vis.map.znear x stat.extent, and the extent of a composed household world is tens of
# metres, which put it several centimetres in front of the lens and cut away whatever is
# that close (a wrist camera lost its own robot's gripper jaws). A real camera has no near
# plane; 1 cm keeps everything a robot camera sees of its own body.
CAMERA_NEAR = 0.01


def clamp_near(scn, near: float) -> None:
    """Move the scene cameras' near plane to at most `near`, keeping the field of view (the
    frustum's sides are given at the near plane, so they scale with it)."""
    for eye in range(2):
        c = scn.camera[eye]
        if c.orthographic or c.frustum_near <= near:
            continue
        s = near / c.frustum_near
        c.frustum_near = near
        c.frustum_top *= s
        c.frustum_bottom *= s
        c.frustum_center *= s
        c.frustum_width *= s


#: mjvGeom's fields in mjvisualize.h's order. Those marked True are not in every MuJoCo
#: this simulator runs: 3.11 added texid, texuniform and texrepeat, and castshadow (4.2,
#: MolmoSpaces', has all four; 3.3.1, RoboCasa's, none); a field is in the layout when the
#: bindings' mjvGeom has it. GeomCull checks the layout against the bindings before it
#: relies on it.
_MJV_GEOM_FIELDS = (
    (("type", np.int32), False), (("dataid", np.int32), False),
    (("objtype", np.int32), False), (("objid", np.int32), False),
    (("category", np.int32), False), (("matid", np.int32), False),
    (("texid", np.int32), True), (("texuniform", np.int32), True),
    (("texcoord", np.int32), False), (("segid", np.int32), False),
    (("size", np.float32, 3), False), (("pos", np.float32, 3), False),
    (("mat", np.float32, 9), False), (("rgba", np.float32, 4), False),
    (("emission", np.float32), False), (("specular", np.float32), False),
    (("shininess", np.float32), False), (("reflectance", np.float32), False),
    (("texrepeat", np.float32, 2), True), (("castshadow", np.uint8), True),
    (("label", np.uint8, 100), False), (("camdist", np.float32), False),
    (("modelrbound", np.float32), False), (("transparent", np.uint8), False))


def mjv_geom_dtype(geom=None) -> np.dtype:
    """mjvGeom's layout in the running MuJoCo: the optional fields `geom` (an MjvGeom of
    the bindings; by default a new one) has."""
    geom = mujoco.MjvGeom() if geom is None else geom
    return np.dtype([f for f, optional in _MJV_GEOM_FIELDS
                     if not optional or hasattr(geom, f[0])], align=True)


MJV_GEOM = mjv_geom_dtype()


class GeomCull:
    """Leaves out of a scene the meshes that can put nothing in the frame mjr_render is
    about to draw: those wholly outside the camera's view frustum that cast no shadow into
    it. The picture is the same pixel for pixel: mjr_render draws every geom of the scene in
    each of its passes (one, and with a shadow-casting light two more: the shadow map and
    the lit pass) whatever the camera sees, and a geom outside the frustum puts no fragment
    in the frame; the shadow map's projection is fixed (the context's shadowClip and the
    camera's clipping planes), and a mesh whose shadow -- its geom's box (`geom_aabb`)
    swept along the light -- misses the frustum writes no shadow-map texel a visible point
    reads. On macOS each mesh draw replays the mesh's display list on the CPU (Apple's
    OpenGL copies every vertex into a Metal buffer at each call), so a robot camera paid
    for every robot mesh in the world three times a frame, those it never sees included.

    Nothing is left out when the scene has what this does not model: a reflective geom
    (its reflection shows geoms outside the frustum), a shadow-casting light that is not
    directional, stereo or an orthographic camera. Only meshes are left out (primitives
    cost little), never one with a label, and every bound has CULL_MARGIN plus four
    shadow-map texels to spare."""

    def __init__(self, scn):
        self.scn = scn
        self.geoms = None
        self.ok = None              # layout checked: True / False (never cull)
        self.lights = scn.lights
        geoms = scn.geoms           # a wrapper per buffer slot: built once, it is slow
        if len(geoms) < 2:
            self.ok = False
            return
        stride = geoms[1].size.ctypes.data - geoms[0].size.ctypes.data
        size_at = MJV_GEOM.fields["size"][1]
        if stride != MJV_GEOM.itemsize or any(
                getattr(geoms[0], f).ctypes.data - geoms[0].size.ctypes.data
                != MJV_GEOM.fields[f][1] - size_at for f in ("pos", "mat", "rgba")):
            self.ok = False
            return
        import ctypes

        buf = (ctypes.c_uint8 * (stride * len(geoms))).from_address(
            geoms[0].size.ctypes.data - size_at)
        self.geoms = np.frombuffer(buf, MJV_GEOM)
        self._wrappers = geoms

    def _check(self, n: int) -> bool:
        """The raw view agrees with the bindings on the geoms now in the scene."""
        g = self.geoms
        for i in range(n):
            w = self._wrappers[i]
            if (int(g["type"][i]) != int(w.type) or int(g["objid"][i]) != int(w.objid)
                    or int(g["category"][i]) != int(w.category)
                    or int(g["segid"][i]) != int(w.segid)
                    or float(g["modelrbound"][i]) != float(w.modelrbound)
                    or float(g["reflectance"][i]) != float(w.reflectance)):
                return False
        return True

    def __call__(self, model, width: int, height: int, shadow_texel: float) -> int:
        """Drops the geoms this frame cannot show from the scene (in place, keeping the
        others' order); returns how many were left out. `model` is the scene's model: a
        mesh is bounded by its geom's box (geom_aabb, in the geom's frame), else by its
        bounding sphere."""
        scn = self.scn
        n = int(scn.ngeom)
        if self.ok is False or n == 0:
            return 0
        if self.ok is None:
            self.ok = self._check(n)
            if not self.ok:
                return 0
        if scn.stereo != mujoco.mjtStereo.mjSTEREO_NONE:
            return 0
        g = self.geoms[:n]
        if np.any((g["reflectance"] > 0) & ((g["type"] == mujoco.mjtGeom.mjGEOM_PLANE)
                                             | (g["type"] == mujoco.mjtGeom.mjGEOM_BOX))):
            return 0
        sweeps = []
        if scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW]:
            for i in range(min(int(scn.nlight), len(self.lights))):
                lt = self.lights[i]
                if not lt.castshadow:
                    continue
                directional = (lt.type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
                               if hasattr(lt, "type") else bool(lt.directional))
                if not directional:
                    return 0
                d = np.asarray(lt.dir, np.float64)
                sweeps.append(d / (np.linalg.norm(d) or 1.0))
        cam = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
        if cam.orthographic:
            return 0
        near, far = float(cam.frustum_near), float(cam.frustum_far)
        hw = float(cam.frustum_width) or \
            0.5 * width / height * (float(cam.frustum_top) - float(cam.frustum_bottom))
        c, b, t = float(cam.frustum_center), float(cam.frustum_bottom), float(cam.frustum_top)
        fwd = np.asarray(cam.forward, np.float64)
        up = np.asarray(cam.up, np.float64)
        right = np.cross(fwd, up)
        # inward normals in camera coordinates (right, up, forward) and offsets: inside
        # where n . p + d >= 0
        planes = np.array([[near, 0.0, -(c - hw)], [-near, 0.0, c + hw],
                           [0.0, near, -b], [0.0, -near, t], [0.0, 0.0, 1.0],
                           [0.0, 0.0, -1.0]])
        offs = np.array([0.0, 0.0, 0.0, 0.0, -near, far])
        norm = np.linalg.norm(planes, axis=1)
        planes, offs = planes / norm[:, None], offs / norm
        R = np.stack([right, up, fwd], axis=1)           # camera to world
        nw = planes @ R.T                                 # world normals
        dw = offs - nw @ np.asarray(cam.pos, np.float64)
        # each geom's box: centre and half sizes in its frame (a sphere's cube where the
        # model gives none), its axes the geom's orientation
        box = np.zeros((n, 6))
        box[:, 3:] = g["modelrbound"][:, None]
        aabb = getattr(model, "geom_aabb", None)
        own = (g["objtype"] == mujoco.mjtObj.mjOBJ_GEOM) & (g["objid"] >= 0)
        if aabb is not None:
            box[own] = aabb[g["objid"][own]]
        axes = g["mat"].astype(np.float64).reshape(n, 3, 3)
        centre = g["pos"].astype(np.float64) + np.einsum("nij,nj->ni", axes, box[:, :3])
        # the box's reach along each plane normal, with the margin
        reach = np.einsum("nki,ni->nk", np.abs(np.einsum("kj,nji->nki", nw, axes)), box[:, 3:])
        reach += CULL_MARGIN + 4.0 * shadow_texel
        outside = centre @ nw.T + dw < -reach
        keep = ~outside.any(axis=1)                       # may be in the frustum
        for L in sweeps:
            # its shadow (the box swept along the light) may reach the frustum: no plane it
            # is wholly outside of and moving away from
            keep |= ~(outside & (nw @ L <= 0.0)[None, :]).any(axis=1)
        keep |= (g["type"] != mujoco.mjtGeom.mjGEOM_MESH) | (g["modelrbound"] <= 0) \
            | (g["label"][:, 0] != 0)
        idx = np.flatnonzero(keep)
        if idx.size == n:
            return 0
        self.geoms[:idx.size] = g[idx]
        scn.ngeom = int(idx.size)
        return n - int(idx.size)


#: what GeomCull adds to every bound, metres
CULL_MARGIN = 0.02


def shadow_clip(model, scene_extent: float | None) -> float:
    """Half-size of the directional-light shadow box: the scene's extent (when known, and
    never more than the model's own) times the model's vis.map.shadowclip."""
    extent = float(model.stat.extent)
    if scene_extent:
        extent = min(extent, float(scene_extent))
    return extent * float(model.vis.map.shadowclip)


def free_camera(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def camera_from_view(view: dict, model) -> tuple[mujoco.MjvCamera, float | None]:
    """An MjvCamera from a control-port viewpoint:

    * `{"camera": "<model camera name>"}` -- a camera of the model (robot cameras are
      `<robot id>/<frame id>`);
    * `{"lookat": [x,y,z], "distance": d, "azimuth": deg, "elevation": deg}`;
    * `{"pos": [x,y,z], "target": [x,y,z]}` -- eye and point looked at.

    Returns the camera and an optional vertical field of view (degrees) override."""
    fovy = view.get("fovy")
    if "camera" in view:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, view["camera"])
        if cid < 0:
            raise KeyError(f"no camera {view['camera']!r}")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cid
        return cam, None
    if "pos" in view:
        pos = np.asarray(view["pos"], float)
        target = np.asarray(view.get("target", view.get("lookat")), float)
        v = target - pos
        dist = float(np.linalg.norm(v)) or 1e-3
        az = math.degrees(math.atan2(v[1], v[0]))
        el = math.degrees(math.asin(max(-1.0, min(1.0, v[2] / dist))))
        return free_camera(target, dist, az, el), fovy
    if "lookat" in view:
        return free_camera(view["lookat"], view.get("distance", 3.0),
                           view.get("azimuth", 90.0), view.get("elevation", -30.0)), fovy
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    return cam, fovy


@dataclass
class RenderJob:
    camera: dict                 # viewpoint (see camera_from_view)
    width: int
    height: int
    rgb: bool = True
    depth: bool = False
    callback: object = None      # fn(result dict | Exception)


class RenderThread(threading.Thread):
    def __init__(self, pool, index: int):
        super().__init__(name=f"render-{index}", daemon=True)
        self.pool = pool
        self.index = index
        self.world = pool.world
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.ctx = None
        self.con = None
        self.scn = None
        self.version = -1
        self.size = None
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_ISLAND] = 0   # textures, not island colours
        # Sites are markers, not surfaces (an object's receptacle box, a sensor frame): no
        # camera sees them, as MolmoSpaces' own renderers draw none (`sitegroup *= 0`)
        self.opt.sitegroup[:] = 0

    def _ensure(self, model, version):
        if version == self.version and self.size == self.pool.max_size:
            return model
        from mujoco import gl_context

        import copy

        w, h = self.size = self.pool.max_size
        # The offscreen buffer is sized for this pool (its largest camera stream, or the
        # largest control-port render); set on a copy so the world's model is never
        # touched from here.
        sized = copy.copy(model)
        sized.vis.global_.offwidth, sized.vis.global_.offheight = w, h
        if self.ctx is None:
            self.ctx = gl_context.GLContext(w, h)
        self.ctx.make_current()
        if self.con is not None:
            self.con.free()
        self.con = mujoco.MjrContext(sized, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        # Directional-light shadows cover +-shadowClip, which MuJoCo takes from the composed
        # world's extent; size them by the scene's own (see World.scene_extent), as the scene
        # file sets them, so its shadow map is not spread over the parked objects too.
        self.con.shadowClip = shadow_clip(model, getattr(self.world, "scene_extent", None))
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self.con)
        self.con.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        self.scn = mujoco.MjvScene(model, maxgeom=MAX_GEOM)
        self.cull = GeomCull(self.scn)
        self.version = version
        self._model = model
        return model

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                try:
                    if self.con is not None:
                        self.ctx.make_current()
                        self.con.free()
                    if self.ctx is not None:
                        self.ctx.free()
                except Exception:
                    pass
                return
            try:
                result = self.render(job)
            except Exception as exc:  # reported to the requester
                result = exc
            # idle before the callback: a job it submits (a stream's next frame) comes here
            self.pool._done(self)
            try:
                job.callback(result)
            except Exception:
                pass

    def render(self, job: RenderJob) -> dict:
        # The world's configuration now (acquisition time), rebuilt on this thread's own
        # MjData: the physics thread only copies a few arrays.
        snap = self.world.snapshot()
        if snap["version"] != self.version or self.size != self.pool.max_size:
            # building the GL context takes long: the frame is acquired once it exists, so
            # a stream's first frame is not stamped with a stale instant
            self._ensure(snap["model"], snap["version"])
            snap = self.world.snapshot()
        model = self._ensure(snap["model"], snap["version"])
        self.ctx.make_current()
        if not hasattr(self, "mirror"):
            from world import Mirror

            self.mirror = Mirror()
        model, data = self.mirror.update(snap)
        stamp, simtime = snap["stamp"], snap["time"]
        cam, fovy = camera_from_view(job.camera, model)
        gg = self.world.scene.geomgroup
        for i in range(6):
            self.opt.geomgroup[i] = int(gg[i]) if i < len(gg) else 0
        mujoco.mjv_updateScene(model, data, self.opt, None, cam,
                               mujoco.mjtCatBit.mjCAT_ALL.value, self.scn)
        if cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
            clamp_near(self.scn, CAMERA_NEAR)
        if fovy is not None:  # a viewpoint's own vertical field of view
            for eye in range(2):
                c = self.scn.camera[eye]
                c.frustum_top = c.frustum_near * math.tan(math.radians(float(fovy)) / 2)
                c.frustum_bottom = -c.frustum_top
        rect = mujoco.MjrRect(0, 0, job.width, job.height)
        if self.pool.cull:
            self.cull(model, job.width, job.height,
                      2.0 * self.con.shadowClip / max(self.con.shadowSize, 1))
        mujoco.mjr_render(rect, self.scn, self.con)
        rgb = np.empty((job.height, job.width, 3), np.uint8) if job.rgb else None
        depth = np.empty((job.height, job.width), np.float32) if job.depth else None
        mujoco.mjr_readPixels(rgb, depth, rect, self.con)
        out = {"stamp": stamp, "sim_time": simtime}
        if rgb is not None:
            out["rgb"] = np.flipud(rgb)
        if depth is not None:
            # the planes this frame was rendered with (vis.map.znear/zfar x stat.extent,
            # or the clamped near plane of a model camera)
            znear = np.float32(self.scn.camera[0].frustum_near)
            zfar = np.float32(self.scn.camera[0].frustum_far)
            c = -(zfar + znear) / (zfar - znear)
            dd = -(np.float32(2) * zfar * znear) / (zfar - znear)
            c = np.float32(-0.5) * c - np.float32(0.5)
            dd = np.float32(-0.5) * dd
            out["depth"] = np.flipud((dd / (depth.astype(np.float64) + c)).astype(np.float32))
        return out


class RenderPool:
    """Render threads, each with its own GL context, built at its first job. A job goes to
    the first idle thread (else to the least loaded), so no more contexts are built than
    renders are in flight at once: a context holds every mesh and texture of the world
    and a shadow map of the scene's shadowsize (iTHOR's 16384 is a 1 GiB texture)."""

    def __init__(self, world, threads: int = 2, max_size=(1920, 1080), cull: bool = True):
        self.world = world
        self.max_size = tuple(max_size)
        self.cull = cull
        self.lock = threading.Lock()
        self.threads = [RenderThread(self, i) for i in range(threads)]
        self.load = [0] * threads        # jobs queued or rendering, per thread
        for t in self.threads:
            t.start()

    def fit(self, width: int, height: int) -> None:
        """Grows the offscreen buffer to hold a `width` x `height` frame: each thread
        rebuilds its render context at its next job. A frame smaller than the buffer is
        the same, pixel for pixel, as one rendered in a buffer of its own size."""
        with self.lock:
            w, h = self.max_size
            if width > w or height > h:
                self.max_size = (max(w, int(width)), max(h, int(height)))

    def submit(self, job: RenderJob) -> None:
        with self.lock:
            i = next((k for k, n in enumerate(self.load) if n == 0), None)
            if i is None:
                i = min(range(len(self.load)), key=self.load.__getitem__)
            self.load[i] += 1
        self.threads[i].jobs.put(job)

    def _done(self, thread) -> None:
        with self.lock:
            self.load[thread.index] -= 1

    def contexts(self) -> int:
        """How many threads have built a render context."""
        return sum(t.con is not None for t in self.threads)

    def close(self) -> None:
        for t in self.threads:
            t.jobs.put(None)

    def render_sync(self, job: RenderJob, timeout: float = 30.0) -> dict:
        box: queue.Queue = queue.Queue(1)
        job.callback = box.put
        self.submit(job)
        res = box.get(timeout=timeout)
        if isinstance(res, Exception):
            raise res
        return res


def png_bytes(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- readings


def joint_readings(world, inst) -> dict:
    """{joint: [position, velocity, effort]} of the robot's hinge and slide joints, by
    their names in the robot's model. Effort is the actuator force at the joint."""
    m, d = world.model, world.data
    out = {}
    for name, j in world.robot_elements(inst, mujoco.mjtObj.mjOBJ_JOINT):
        if int(m.jnt_type[j]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        out[name] = [float(d.qpos[qa]), float(d.qvel[va]), float(d.qfrc_actuator[va])]
    return out


def joint_gravcomp(world, inst) -> dict:
    """{joint: gravity compensation force} of the robot's hinge and slide joints: the part
    of the joint's force that the model's gravcomp applies (MuJoCo's qfrc_gravcomp). A
    joint with actuatorgravcomp carries it in its effort (`joint_readings`)."""
    m, d = world.model, world.data
    out = {}
    for name, j in world.robot_elements(inst, mujoco.mjtObj.mjOBJ_JOINT):
        if int(m.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            out[name] = float(d.qfrc_gravcomp[m.jnt_dofadr[j]])
    return out


def body_pose(world, body_id: int) -> dict:
    d = world.data
    return {"pos": [float(x) for x in d.xpos[body_id]],
            "quat": [float(x) for x in d.xquat[body_id]]}


def base_reading(world, inst) -> dict:
    """World pose of the robot's top body, its world linear velocity and its angular
    velocity in its own frame."""
    m, d = world.model, world.data
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, inst.prefix + inst.rm.root)
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
    lvel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, lvel, 1)
    out = body_pose(world, b)
    out["linvel_world"] = [float(x) for x in vel[3:]]
    out["angvel_world"] = [float(x) for x in vel[:3]]
    out["linvel_local"] = [float(x) for x in lvel[3:]]
    out["angvel_local"] = [float(x) for x in lvel[:3]]
    return out


def site_readings(world, inst, names, imu: bool = False) -> dict:
    """Pose (and, for IMUs, angular velocity and specific force in the site frame)."""
    m, d = world.model, world.data
    out = {}
    need_acc = imu
    if need_acc:
        mujoco.mj_rnePostConstraint(m, d)
    for n in names:
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, inst.prefix + n)
        if s < 0:
            continue
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.site_xmat[s])
        row = {"pos": [float(x) for x in d.site_xpos[s]], "quat": [float(x) for x in q]}
        if imu:
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, v, 1)
            a = np.zeros(6)
            mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_SITE, s, a, 1)
            row["gyro"] = [float(x) for x in v[:3]]
            row["accel"] = [float(x) for x in a[3:]]
        out[n] = row
    return out


def lidar_scan(m, d, inst, site: str, angle_min: float, angle_max: float, samples: int,
               range_min: float, range_max: float, own=None) -> np.ndarray:
    """Planar ranges from the lidar site's frame (x forward, z up), counter-clockwise
    from angle_min, hitting everything but the robot's own bodies; inf beyond range.
    `m, d` may be a Mirror of the world (the scan then runs off the physics thread)."""
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, inst.prefix + site)
    if s < 0:
        raise KeyError(f"no lidar site {site!r}")
    R = d.site_xmat[s].reshape(3, 3)
    origin = d.site_xpos[s].copy()
    ang = angle_min + np.arange(samples) * ((angle_max - angle_min) / max(samples - 1, 1)) \
        if samples > 1 else np.array([angle_min])
    local = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
    vec = (local @ R.T).astype(np.float64)
    geomid = np.zeros(samples, np.int32)
    dist = np.zeros(samples, np.float64)
    # Exclude this robot's own geometry: rays start at its root body's tree. mj_multiRay
    # excludes one body; own-body hits are filtered by walking past them.
    if own is None:
        own = mjutil.subtree(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                  inst.prefix + inst.rm.root))
    group = np.array([1, 1, 1, 1, 1, 1], np.uint8)
    try:  # MuJoCo >= 3.5 adds a `normal` output before nray
        mujoco.mj_multiRay(m, d, origin, vec.flatten(), group, 1, -1, geomid, dist, None,
                           samples, range_max + 0.5)
    except TypeError:
        mujoco.mj_multiRay(m, d, origin, vec.flatten(), group, 1, -1, geomid, dist, samples,
                           range_max + 0.5)
    for i in np.nonzero(geomid >= 0)[0]:
        guard = 0
        o = origin.copy()
        acc = 0.0
        while geomid[i] >= 0 and m.geom_bodyid[geomid[i]] in own and guard < 8:
            step = dist[i] + 1e-4
            acc += step
            o = o + vec[i] * step
            gid = np.zeros(1, np.int32)
            dd = mujoco.mj_ray(m, d, o, vec[i], group, 1, int(m.geom_bodyid[geomid[i]]), gid)
            geomid[i], dist[i] = gid[0], dd
            guard += 1
        if geomid[i] >= 0:
            dist[i] += acc
    ranges = np.where(geomid >= 0, dist, np.inf).astype(np.float32)
    ranges[(ranges < range_min)] = np.inf
    ranges[(ranges > range_max)] = np.inf
    return ranges
