"""Convex collision pieces the model generators cut out of a mesh.

MuJoCo collides a mesh as its convex hull, which fills the room between the fingers of a hand.
`cell_points` gives the part of a mesh inside an axis-aligned cell of the link, whose own hull
follows the mesh; `farthest` keeps only the points that span that hull. Standard library only.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path


def triangles(stl: Path, place=tuple) -> list:
    """A binary STL's triangles, each vertex as `place` maps it (into the link frame)."""
    data = stl.read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    out = []
    for k in range(n):
        v = struct.unpack_from("<9f", data, 84 + 50 * k + 12)
        out.append([tuple(place(v[i:i + 3])) for i in (0, 3, 6)])
    return out


def _clip(polygon, axis, cut, side):
    """The part of a polygon on one side (1 above, -1 below) of a plane across an axis."""
    out = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        da, db = side * (a[axis] - cut), side * (b[axis] - cut)
        if da >= 0:
            out.append(a)
        if da * db < 0:
            s = (cut - a[axis]) / (b[axis] - a[axis])
            out.append(tuple(x + s * (y - x) for x, y in zip(a, b)))
    return out


def cell_points(tris, cell) -> set:
    """The corners of the mesh's surface inside a cell, {axis: (low, high)} in m: an axis the
    cell does not name is not cut."""
    points = set()
    for polygon in tris:
        for axis, (lo, hi) in cell.items():
            polygon = _clip(_clip(polygon, axis, lo, 1), axis, hi, -1)
        points.update(polygon)
    return points


def even_directions(n: int) -> list:
    """`n` directions spread evenly over the sphere."""
    out = []
    for i in range(n):
        z = 1 - (2 * i + 1) / n
        r, turn = math.sqrt(1 - z * z), i * math.pi * (3 - math.sqrt(5))
        out.append((r * math.cos(turn), r * math.sin(turn), z))
    return out


def box_directions() -> list:
    """The directions of a box's corners, and those next to its faces: with these a slab keeps
    its edges, which evenly spread directions cut off."""
    return [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)] + [
        tuple(s if k == j else e for k in range(3))
        for j in range(3) for e in (-0.05, 0.05) for s in (-1, 1)]


def farthest(points, directions) -> list:
    """The farthest of the points in each direction, without repeats."""
    kept, points = [], sorted(points)
    for d in directions:
        far = max(points, key=lambda p: sum(x * y for x, y in zip(p, d)))
        if far not in kept:
            kept.append(far)
    return kept


def vertices(points) -> str:
    """The points as a MuJoCo mesh's `vertex`, to 0.01 mm."""
    return "  ".join(" ".join(f"{c:.5f}" for c in p) for p in points)
