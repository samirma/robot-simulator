"""The table sets of `--objects` (spec §2.3 *Table sets*): tasks for two arms on one table.

Unlike a task set's, a table set's objects are the simulator's own models, stand at places
relative to the table and not to an arm, and may hold joints or be fixed to the table. Each
model is an MJCF document built here, its origin at its foot, its root body named as the
object; `worktop_objects.set_objects` puts a set in place of the six.

Places are (u, v, height, heading): metres and radians in the set's area, `AREA` long and
wide, centred on the worktop's top face with u along its longer side (+x or +y) and v a
quarter turn left of u; heights are above the top face.

The coffee machine, its tray, lever, capsule holder and the paper cup are those of the user's
house model (`house_sim`, 16f2fe3, `zones/living.py` `coffee_corner`), with the holder's well
emptied, the slot's sill sloping further down and a loose capsule added. The phone, its stand,
the charger, its cable and plug are those of its `renders/charger/charger.py`, with the stand
loose, a longer plug and cable, and a collar round the port; `plug_latch.py` snaps the plug in.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

#: length and width (m) of the area a table set's places are in
AREA = (1.40, 0.84)

_DEFAULTS = """
<default>
  <geom type="box" contype="1" conaffinity="15" group="1" condim="4" friction="0.9 0.01 0.001"
        solref="0.006 1" solimp="0.95 0.99 0.001"/>
  <default class="hidden"><geom group="4"/></default>
  <default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
</default>"""


def _f(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.atleast_1d(values))


def _geom(kind, size, pos=(0, 0, 0), look="", mass=None, cls=None, euler=None, **more) -> str:
    """A geom; without a mass it is only drawn."""
    cls = cls or ("visual" if mass is None else None)
    attrs = {"type": kind, "size": _f(size), "pos": _f(pos), "material": look, "class": cls,
             "euler": None if euler is None else _f(euler),
             "mass": None if mass is None else _f(mass), **more}
    return "<geom " + " ".join(f'{k}="{v}"' for k, v in attrs.items() if v) + "/>"


def _document(name: str, body: str, materials: dict, meshes: str = "") -> str:
    looks = "".join(f'<material name="{n}" rgba="{rgba}" specular="{s}" shininess="{h}"/>'
                    for n, (rgba, s, h) in materials.items())
    return (f'<mujoco model="{name}"><compiler angle="degree"/>{_DEFAULTS}'
            f'<asset>{looks}{meshes}</asset>'
            f'<worldbody><body name="{name}">{body}</body></worldbody></mujoco>')


def _surface(name: str, vertices, faces) -> str:
    """An open drawn surface, seen from the side its triangles' normals point to."""
    return (f'<mesh name="{name}" inertia="shell" vertex="'
            + " ".join(f"{c:.5f}" for v in vertices for c in v)
            + '" face="' + " ".join(str(i) for f in faces for i in f) + '"/>')


def _lathe(name: str, profile, n: int = 48) -> str:
    """A round body: `profile` (r, z) from the axis at the bottom, outwards, up and back."""
    pts, faces = [], []
    for r, z in profile:
        for k in range(n + 1):
            a = 2 * math.pi * (k % n) / n
            pts.append((max(r, 1e-4) * math.cos(a), max(r, 1e-4) * math.sin(a), z))
    for i in range(len(profile) - 1):
        for k in range(n):
            a = i * (n + 1) + k
            faces += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
    return _surface(name, pts, faces)


def _shell_patch(name: str, radius: float, t: float, pitch, side, n: int, m: int) -> str:
    """A patch of thickness `t` of a sphere whose poles are its lateral axis: `pitch` the
    range from the front upwards, `side` the range towards a pole (degrees)."""
    outer, inner = [], []
    for i in range(n + 1):
        for k in range(m + 1):
            g = math.radians(pitch[0] + (pitch[1] - pitch[0]) * i / n)
            b = math.radians(side[0] + (side[1] - side[0]) * k / m)
            p = np.array([math.cos(b) * math.cos(g), math.sin(b), math.cos(b) * math.sin(g)])
            outer.append(p * radius)
            inner.append(p * (radius - t))
    faces, k0 = [], len(outer)
    for i in range(n):
        for j in range(m):
            a = i * (m + 1) + j
            for x, y, z in ((a, a + m + 1, a + m + 2), (a, a + m + 2, a + 1)):
                faces += [(x, z, y), (x + k0, y + k0, z + k0)]
    rim = (list(range(m + 1)) + [i * (m + 1) + m for i in range(1, n + 1)]
           + [n * (m + 1) + k for k in range(m - 1, -1, -1)]
           + [i * (m + 1) for i in range(n - 1, 0, -1)])
    for a, b in zip(rim, rim[1:] + rim[:1]):
        faces += [(a, b, b + k0), (a, b + k0, a + k0), (a, b + k0, b), (a, a + k0, b + k0)]
    return _surface(name, outer + inner, faces)


# ---------------------------------------------------------------- the coffee set

_LOOKS = {
    "gloss": ("0.07 0.072 0.082 1", 1.0, 0.75),
    "black": ("0.06 0.06 0.065 1", 0.3, 0.2),
    "tank": ("0.25 0.27 0.30 0.35", 0.8, 0.9),
    "visor": ("0.10 0.103 0.118 1", 1.0, 0.8),
    "badge": ("0.05 0.12 0.36 1", 0.3, 0.2),
    "lining": ("0.05 0.05 0.055 1", 0.1, 0.2),
    "gunmetal": ("0.17 0.19 0.22 1", 0.4, 0.2),
    "mouth": ("0.17 0.17 0.175 1", 0.1, 0.2),
}

#: smooth plastic on smooth plastic: the holder, the slot it slides in, and the capsule
_SMOOTH = {"friction": "0.3 0.01 0.001"}
#: the holder's rail above the machine's foot, and the lever's axis (m)
_SLOT_Z, _HEAD_Z = 0.150, 0.205
#: the sill in front of the slot: its slope (deg) and half its length (m)
_SILL_SLOPE, _SILL_HALF = 18.0, 0.0095


def tray() -> str:
    b = _geom("cylinder", (0.210, 0.006), (0, 0, 0.006), "wood", 0.6, "hidden")
    for i in range(36):
        a = math.radians(10 * i)
        # the rim hangs on the base, 2 mm clear of the table: 36 plates standing on it would
        # be 144 contacts in every step
        b += _geom("box", (0.004, 0.0188, 0.023),
                   (0.210 * math.cos(a), 0.210 * math.sin(a), 0.025), "wood", 0.010, "hidden",
                   (0, 0, 10 * i))
    b += '<geom class="visual" type="mesh" mesh="tray" material="wood"/>'
    profile = ((0, 0), (.2125, 0), (.2140, .0015), (.2140, .0465), (.2125, .048), (.2075, .048),
               (.2060, .0465), (.2060, .0123), (0, .0123))
    return _document("tray", b, {"wood": ("0.80 0.62 0.34 1", 0.15, 0.2)},
                     _lathe("tray", profile))


def coffee_machine() -> str:
    """The machine, its front at +x: body, tank, cup stand and a head with the holder's slot;
    `lever`, the band over the head's front, tips up about the head's lateral axis (0 deg
    locks the holder in, 50 deg is open) and stays where dry friction leaves it; `outlet`, a
    point without mass or contact where the coffee comes out."""
    b = (_geom("cylinder", (0.072, 0.07225), (-0.040, 0, 0.07225), "gloss", 1.0)
         + _geom("cylinder", (0.076, 0.015), (-0.040, 0, 0.015), "gloss")
         + _geom("cylinder", (0.060, 0.008), (0.060, 0, 0.008), "black", 0.3)
         + _geom("cylinder", (0.066, 0.007), (0.060, 0, 0.023), "gloss", 0.15)
         + _geom("cylinder", (0.059, 0.0005), (0.060, 0, 0.0305), "lining")
         + _geom("cylinder", (0.048, 0.1175), (-0.088, 0, 0.1295), "tank", 0.25)
         + _geom("cylinder", (0.029, 0.002), (0.0325, 0, 0.083), "badge", euler=(0, 90, 0))
         + _geom("capsule", 0.0042, look="black", fromto="-0.05 0 0.265 -0.056 0 0.306"))
    for i in range(7):                                  # the grate's curved ribs
        x = -0.045 + 0.0145 * i
        w = math.sqrt(0.057 ** 2 - max(abs(x), abs(x + 0.006)) ** 2)
        q = [(0.060 + x + 0.006 * (1 - t * t), w * t, 0.032) for t in (-1, -.6, -.2, .2, .6, 1)]
        b += "".join(_geom("capsule", 0.0016, look="gunmetal", fromto=_f([*p, *r]))
                     for p, r in zip(q, q[1:]))
    # the head: rail, roof, back and both sides of the slot, and the sill sloping down in
    # front of the rail, so that a holder offered a little low still finds it
    s, c = math.sin(math.radians(_SILL_SLOPE)), math.cos(math.radians(_SILL_SLOPE))
    b += (_geom("box", (_SILL_HALF, 0.036, 0.0025),
                (0.0150 + _SILL_HALF * c - 0.0025 * s, 0, _SLOT_Z - _SILL_HALF * s - 0.0025 * c),
                "black", 0.01, euler=(0, _SILL_SLOPE, 0), **_SMOOTH)
          + _geom("box", (0.035, 0.036, 0.0025), (-0.020, 0, _SLOT_Z - 0.0025), "black", 0.08, **_SMOOTH)
          + _geom("box", (0.0475, 0.036, 0.0165), (-0.0075, 0, 0.1985), "black", 0.08, **_SMOOTH)
          + _geom("box", (0.014, 0.036, 0.0275), (-0.046, 0, 0.1725), "black", 0.08, **_SMOOTH))
    for y in (-0.049, 0.049):
        b += _geom("box", (0.040, 0.013, 0.035), (-0.010, y, 0.185), "black", 0.08, **_SMOOTH)
    for mesh, turn in (("head", 0), ("cheek", 0), ("cheek", 180)):
        b += (f'<geom class="visual" type="mesh" mesh="{mesh}" material="gloss" '
              f'pos="0 0 {_HEAD_Z}" euler="0 0 {turn}"/>')
    b += (_geom("box", (0.0315, 0.0355, 0.0002), (-0.0165, 0, 0.1500), "mouth")
          + _geom("box", (0.0003, 0.0355, 0.0155), (-0.0318, 0, 0.1655), "mouth"))
    for y in (-0.0358, 0.0358):
        b += _geom("box", (0.030, 0.0003, 0.0155), (0, y, 0.1655), "mouth")
    lever = (_geom("box", (0.002, 0.020, 0.005), (0.0535, 0, -0.0475), "black", 0.002)
             + '<geom class="visual" type="mesh" mesh="visor" material="visor"/>')
    for i in range(7):
        g = math.radians(-50 + 19 * i)
        lever += _geom("box", (0.0015, 0.046, 0.0132),
                       (0.081 * math.cos(g), 0, 0.081 * math.sin(g)), "gloss", 0.012, "hidden",
                       (0, -math.degrees(g), 0))
    g = math.radians(27)
    lever += _geom("cylinder", (0.0165, 0.0006), (0.0834 * math.cos(g), 0, 0.0834 * math.sin(g)),
                   "badge", euler=(0, 63, 0))
    b += (f'<body name="lever" pos="0 0 {_HEAD_Z}"><joint name="lever" type="hinge" '
          'axis="0 -1 0" range="0 50" limited="true" damping="0.02" frictionloss="0.4" '
          'armature="0.0008" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.001"/>'
          f'{lever}</body><body name="outlet" pos="0.068 0 0.140"/>')
    return _document("coffee_machine", b, _LOOKS,
                     _shell_patch("visor", .0832, .003, (-57, 70), (-38, 38), 20, 12)
                     + _shell_patch("head", .0800, .003, (62, 303), (-41, 41), 30, 10)
                     + _shell_patch("cheek", .0820, .003, (0, 360), (39.5, 89.9), 40, 8))


def capsule_holder() -> str:
    """A square frame with an open round well, 44 mm wide and 22 mm deep, and a tongue at its
    front (+x). The well's centre is 1 mm ahead of the origin."""
    k = _SMOOTH
    b = (_geom("box", (0.031, 0.031, 0.0015), (0.001, 0, 0.0015), "holder", 0.015, **k)
         + _geom("box", (0.0085, 0.012, 0.005), (0.0405, 0, 0.005), "holder", 0.008, **k)
         + _geom("box", (0.002, 0.020, 0.006), (0.032, 0, 0.016), "holder"))
    for i in range(12):
        a = i * math.pi / 6
        b += _geom("box", (0.0022, 0.0068, 0.0115),
                   (0.001 + 0.0245 * math.cos(a), 0.0245 * math.sin(a), 0.0135), "holder", 0.002,
                   euler=(0, 0, 30 * i), **k)
    for size, pos in (((.002, .022, .0115), (-.028, 0)), ((.002, .022, .0115), (.030, 0)),
                      ((.022, .002, .0115), (.001, -.029)), ((.022, .002, .0115), (.001, .029))):
        b += _geom("box", size, (*pos, 0.0135), "holder", 0.004, **k)
    for x in (-0.0205, 0.0225):
        for y in (-0.0215, 0.0215):
            b += _geom("cylinder", (0.0095, 0.0115), (x, y, 0.0135), "holder")
    return _document("capsule_holder", b, {"holder": ("0.80 0.80 0.78 1", 0.3, 0.3)})


def capsule() -> str:
    """A closed coffee capsule, 41 mm wide and 25 mm high, its lower edge bevelled 2 mm: one
    convex piece, whose bevel slides off the well's rim (stacked cylinders catch on it)."""
    b = ('<geom class="hidden" type="mesh" mesh="hull" mass="0.012" '
         f'friction="{_SMOOTH["friction"]}"/>'
         '<geom class="visual" type="mesh" mesh="capsule" material="foil"/>')
    hull = " ".join(_f([r * math.cos(a), r * math.sin(a), z])
                    for r, z in ((.0185, 0), (.0205, .002), (.0205, .025))
                    for a in (math.pi * k / 16 for k in range(32)))
    return _document("capsule", b, {"foil": ("0.08 0.55 0.24 1", 0.6, 0.6)},
                     f'<mesh name="hull" vertex="{hull}"/>'
                     + _lathe("capsule", ((0, 0), (.0185, 0), (.0205, .002), (.0205, .0245),
                                          (.0200, .025), (0, .025))))


def paper_cup() -> str:
    """An empty paper cup, 64 mm wide and 85 mm high; drawn open, closed for contact."""
    b = (_geom("cylinder", (0.032, 0.0408), (0, 0, 0.0408), "paper", 0.020, "hidden")
         + _geom("cylinder", (0.0304, 0.0017), (0, 0, 0.0833), "paper", 0.010, "hidden")
         + '<geom class="visual" type="mesh" mesh="cup" material="paper"/>')
    return _document("paper_cup", b, {"paper": ("0.72 0.40 0.28 1", 0.08, 0.2)},
                     _lathe("cup", ((0, 0), (.0315, 0), (.0320, .0005), (.0320, .0845),
                                    (.0316, .0850), (.0308, .0850), (.0304, .0845),
                                    (.0304, .0030), (0, .0030))))


# ---------------------------------------------------------------- the phone set

#: half the phone's width, length and thickness (m)
PHONE = (0.0375, 0.0775, 0.0045)
#: the phone's middle above the table (m) and how far it leans back (deg)
_PHONE_Z, _LEAN = 0.080, 15.0
#: half the port's width and thickness, its depth, and the bevel of its mouth: how much
#: wider, thicker and over which depth (m)
_PORT, _MOUTH = (0.00455, 0.00165, 0.0080), (0.0014, 0.0018, 0.0030)
#: the plug: half the grip's width and thickness, its length; half the tip's, its length
GRIP, TIP = (0.0060, 0.0035, 0.028), (0.00415, 0.00125, 0.0065)
#: the collar: half its inner width and thickness at the phone, how much more at its open
#: end (the plug's error it takes), its depth and wall (m)
_COLLAR, _CATCH, _COLLAR_DEPTH, _COLLAR_WALL = (0.00605, 0.00355), 0.0050, 0.0080, 0.0025
#: the cable: pieces, length and radius (m)
CABLE, CABLE_LENGTH, _CABLE_R = 24, 0.60, 0.0018

_PHONE_LOOKS = {
    "white": ("0.93 0.93 0.92 1", 0.3, 0.3), "case": ("0.05 0.05 0.06 1", 0.6, 0.6),
    "metal": ("0.35 0.36 0.38 1", 0.6, 0.6), "tip": ("0.75 0.76 0.78 1", 0.8, 0.8),
    "grip": ("0.05 0.20 0.65 1", 0.3, 0.3),
    "collar": ("0.90 0.45 0.10 1", 0.2, 0.2), "stand": ("0.62 0.66 0.70 1", 0.2, 0.2),
}


def _lean_quat():
    """The phone's axes -- x up its short side, y away from the port, z out of the screen --
    for a screen facing -y and the port at +x of the object."""
    s, c = math.sin(math.radians(_LEAN)), math.cos(math.radians(_LEAN))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.array([[0, -1, 0], [s, 0, -c], [c, 0, s]], float).ravel())
    return q


def _ring(inner, more, depth, wall, y0, look, mass, friction) -> str:
    """Four plates round the port's axis (y), `inner` half openings (x, z) at `y0` widening by
    `more` over `depth` towards -y; smooth whatever slides on
    them (`priority`: the plug's grip is made to be held)."""
    b = ""
    for axis in (0, 1):
        a = math.atan2(more[axis], depth)
        half = math.hypot(more[axis], depth) / 2
        off = inner[axis] + more[axis] / 2 + wall / 2 * math.cos(a)
        y = y0 - depth / 2 + wall / 2 * math.sin(a)
        across = inner[1 - axis] + more[1 - axis] + (wall if axis == 0 else 0.0)
        for s in (-1, 1):
            if axis == 0:
                size, pos, turn = (wall / 2, half, across), (s * off, y, 0), (0, 0, s * math.degrees(a))
            else:
                size, pos, turn = (across, half, wall / 2), (0, y, s * off), (-s * math.degrees(a), 0, 0)
            b += _geom("box", size, pos, look, mass / 4, euler=turn, friction=friction,
                       priority="1")
    return b


def phone() -> str:
    """The phone, landscape: its body `phone` at its middle, the port's mouth `port` (without
    mass or contact) on its short side at +x, the collar fixed round it. The screen shows a
    battery once the plug is in (`plug_latch.py`)."""
    hx, hy, hz = PHONE
    w, h, depth = _PORT
    mw, mh, md = _MOUTH
    smooth = "0.2 0.01 0.001"
    b = _geom("box", (hx, hy - depth / 2, hz), (0, depth / 2, 0), "case", 0.164)
    long = (depth - md) / 2
    for s in (-1, 1):
        b += _geom("box", ((hx - w) / 2, long, hz), (s * (hx + w) / 2, -hy + md + long, 0), "case",
                   0.008, friction=smooth)
        b += _geom("box", (w, long, (hz - h) / 2), (0, -hy + md + long, s * (hz + h) / 2), "metal",
                   0.001, friction=smooth)
        b += _geom("box", ((hx - w - mw) / 2, md / 2, hz), (s * (hx + w + mw) / 2, -hy + md / 2, 0),
                   "case", 0.001)
        b += _geom("box", (w + mw, md / 2, (hz - h - mh) / 2),
                   (0, -hy + md / 2, s * (hz + h + mh) / 2), "metal", 0.0005)
    b += _ring((w, h), (mw, mh), md, 0.0006, -hy + md, "metal", 0.001, smooth)
    b += _ring(_COLLAR, (_CATCH, _CATCH), _COLLAR_DEPTH, _COLLAR_WALL, -hy, "collar", 0.004, smooth)
    b += (_geom("box", (hx - 0.003, hy - 0.003, 0.0002), (0, 0, hz + 0.0002), name="screen",
                rgba="0.02 0.03 0.05 1")
          + _geom("box", (0.011, 0.022, 0.0002), (0, 0, hz + 0.0005), name="battery", rgba="0 0 0 0")
          + _geom("box", (0.009, 0.012, 0.0002), (0, 0.007, hz + 0.0008), name="level",
                  rgba="0 0 0 0")
          + f'<body name="port" pos="{_f((0, -hy, 0))}"/>')
    return _document("phone", b, _PHONE_LOOKS).replace(
        '<body name="phone">', f'<body name="phone" pos="0 0 {_PHONE_Z}" quat="{_f(_lean_quat())}">')


def stand() -> str:
    """The phone's loose stand, 60 g: a foot reaching 50 mm to either side, friction 0.45 with
    the table whatever the table's own (`priority`), and a cradle open at the port."""
    hx, hy, hz = PHONE
    b = (_geom("box", (0.050, 0.045, 0.004), (0, 0.020, 0.004), "stand", 0.036,
               friction="0.45 0.01 0.001", priority="1")
         + _geom("box", (0.012, 0.005, 0.034), (0, 0.024, 0.042), "stand", 0.005)
         + f'<body name="cradle" pos="0 0 {_PHONE_Z}" quat="{_f(_lean_quat())}">'
         + _geom("box", (0.034, 0.060, 0.003), (0, 0, -hz - 0.0033), "stand", 0.009)
         + _geom("box", (0.003, 0.060, 0.0085), (-hx - 0.0032, 0, 0.0015), "stand", 0.004)
         + _geom("box", (0.004, 0.060, 0.0015), (-hx + 0.001, 0, hz + 0.002), "stand", 0.002))
    for s in (-1, 1):                       # end stops, low enough to leave the port free
        b += _geom("box", (0.010, 0.0015, 0.007), (-hx + 0.007, s * (hy + 0.0021), 0), "stand", 0.001)
        b += _geom("box", (0.003, 0.010, 0.007), (-hx - 0.0032, s * (hy - 0.008), 0), "stand", 0.001)
    return _document("stand", b + "</body>", _PHONE_LOOKS)


#: places (u, v) in the set's area: the plug's middle, lying along v with its tip to -v, the
#: height of its axis on the rest, and the charger block
_PLUG, _REST_H, _BLOCK = (1.285, 0.42), 0.012, (1.15, 0.74)


def plug_rest() -> str:
    """What the plug lies on: 12 mm high and narrower than the plug, so that fingers from
    above reach round its whole thickness."""
    return _document("plug_rest", _geom("box", (0.0040, 0.011, _REST_H / 2), (0, 0, _REST_H / 2),
                                        "white", 0.01), _PHONE_LOOKS)


def _cable_points(start, end):
    """The ends of the cable's pieces, `start` at the block to `end` at the plug: one open
    bend on the +u side, away from the reBot, as far out as its length asks."""
    ahead = np.array([math.cos(math.radians(40)), math.sin(math.radians(40))])
    behind = 0.40 * np.array([math.sqrt(0.5), math.sqrt(0.5)])

    def curve(k):
        s = np.linspace(0, 1, 2000)[:, None]
        p = ((1 - s) ** 3 * start + 3 * s * (1 - s) ** 2 * (start + k * ahead)
             + 3 * s ** 2 * (1 - s) * (end + behind) + s ** 3 * end)
        return p, np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if curve(k)[1][-1] < CABLE_LENGTH else (lo, k)
    p, s = curve(k)
    at = np.linspace(0, s[-1], CABLE + 1)
    xy = np.column_stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])])
    # up from the table to the plug's axis over the last pieces
    rise = np.clip((at - (CABLE_LENGTH - 0.10)) / 0.08, 0, 1)
    z = _CABLE_R + 0.0002 + (_REST_H + GRIP[1] - _CABLE_R) * rise ** 2 * (3 - 2 * rise)
    return np.column_stack([xy, z])


def charger() -> str:
    """The charger block, fixed, its cable and, at the cable's end, the body `plug`: its origin
    at the grip's front face, the tip ahead of it along -x, the grip and the cable behind."""
    def turn(d):                            # x along the piece, y level
        x = d / np.linalg.norm(d)
        y = np.array([-x[1], x[0], 0.0]) / math.hypot(x[0], x[1])
        return np.column_stack([x, y, np.cross(x, y)])

    def quat(rot):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, rot.ravel())
        return _f(q)

    block = np.array(_BLOCK)
    back = np.array([_PLUG[0], _PLUG[1] + GRIP[2] / 2]) - block        # the grip's cable end
    pts = _cable_points(np.array([0.025, 0.0]), back)
    b = _geom("box", (0.025, 0.025, 0.014), (0, 0, 0.014), "white", 0.05)
    rot, length = np.eye(3), 0.0
    for i in range(CABLE):
        step = pts[i + 1] - pts[i]
        now = turn(step)
        joint = "" if i == 0 else (f'<joint name="cable_{i}" type="ball" stiffness="0.004" '
                                   'damping="0.0004" armature="1e-6"/>')
        pos = pts[0] if i == 0 else (length, 0, 0)
        length = float(np.linalg.norm(step))
        b += (f'<body name="cable_{i}" pos="{_f(pos)}" quat="{quat(rot.T @ now)}">{joint}'
              + _geom("capsule", _CABLE_R, look="white", mass=0.03 * length, contype="0",
                      conaffinity="9", friction="0.4 0.01 0.001",       # 8: the house's fixed things
                      fromto=_f((0, 0, 0, length, 0, 0))))
        rot = now
    plug = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])              # x along +v
    w, h, n = GRIP
    tw, th, tn = TIP
    b += (f'<body name="plug" pos="{_f((length, 0, 0) + rot.T @ plug @ [-n, 0, 0])}" '
          f'quat="{quat(rot.T @ plug)}"><joint name="plug" type="ball" pos="{n} 0 0" '
          'stiffness="0.006" damping="0.0006" armature="1e-6"/>'
          + _geom("box", (n / 2, w, h), (n / 2, 0, 0), "grip", 0.005, friction="1.5 0.01 0.001")
          # the tip, its front edge rounded off
          + _geom("box", ((tn - 0.001) / 2, tw, th), (-(tn - 0.001) / 2, 0, 0), "tip", 0.0008,
                  friction="0.2 0.01 0.001")
          + _geom("box", (0.0005, tw - 0.0006, th - 0.0006), (-tn + 0.0005, 0, 0), "tip", 0.0002,
                  friction="0.2 0.01 0.001")
          + "</body>" + "</body>" * CABLE)
    return _document("charger", b, _PHONE_LOOKS)


def _beside(place, offset):
    """(u, v) of `offset` (ahead, to the left) from `place` (u, v, heading)."""
    u, v, a = place
    x, y = offset
    return u + x * math.cos(a) - y * math.sin(a), v + x * math.sin(a) + y * math.cos(a)


#: the machine's front faces the reBot's base at (0.46, 0.20)
_MACHINE = (0.22, 0.62, math.atan2(0.20 - 0.62, 0.46 - 0.22))
#: the machine's foot above the table: on its tray
_FOOT = 0.0125

SETS = {
    "coffee": {
        "engine": "molmospaces",
        "objects": {
            "tray": (tray, (*_beside(_MACHINE, (0.005, 0.068)), 0.0, 0.0)),
            "coffee_machine": (coffee_machine, (*_MACHINE[:2], _FOOT, _MACHINE[2])),
            "capsule_holder": (capsule_holder,
                               (*_MACHINE[:2], _FOOT + _SLOT_Z + 0.0005, _MACHINE[2])),
            "capsule": (capsule, (1.285, 0.42, 0.0, 0.0)),
            "paper_cup": (paper_cup, (1.27, 0.55, 0.0, 0.0)),
        },
        "fixed": (),
    },
    "charge-phone": {
        "engine": "molmospaces",
        "objects": {
            "stand": (stand, (0.75, 0.365, 0.0, math.pi / 2)),
            "phone": (phone, (0.75, 0.365, 0.0, math.pi / 2)),
            "plug_rest": (plug_rest, (*_PLUG, 0.0, 0.0)),
            "charger": (charger, (*_BLOCK, 0.0, 0.0)),
        },
        "fixed": ("plug_rest", "charger"),
        "latch": True,                          # `plug_latch.py`
    },
}
