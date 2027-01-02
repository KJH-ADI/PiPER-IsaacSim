"""Sample the same joint paths as the real A cycle against the saved workcell."""
from itertools import pairwise

import coal
import numpy as np
from pxr import UsdGeom

from .model import model
from .settings import OPEN_MM
from . import clearance as scene


def bin_walls():
    corners = np.indices((2, 2, 2)).reshape(3, -1).T - .5
    walls = []
    for prim in scene.s.GetPrimAtPath("/World/OpenBin").GetChildren():
        if prim.IsA(UsdGeom.Cube):
            transform = np.asarray(scene.cache.GetLocalToWorldTransform(prim))
            points = corners * prim.GetAttribute("size").Get()
            walls.append(scene.hull(points @ transform[:3, :3] + transform[3, :3]))
    if len(walls) != 5:
        raise RuntimeError("Unexpected bin geometry")
    return walls


def validate(path, limits, *, transit=False, placing=False, opening=None, samples=None):
    if limits.shape != (6, 3) or not np.isfinite(limits).all():
        raise ValueError("Invalid limits")
    low, high, speed = limits.T
    angles = np.asarray(path)
    if samples is not None:
        # A curved join must be checked on its actual samples, not the endpoint chord.
        if len(path) != 2 or not np.array_equal(samples[[0, -1]], angles):
            raise ValueError("Mismatched curve endpoints")
        angles = samples
    if (not np.isfinite(angles).all() or np.any(speed <= 0)
            or np.any(angles < low) or np.any(angles > high)):
        raise ValueError("Invalid joint path")
    _, fk, _, _ = model(scene.s)
    walls = bin_walls()
    # Include intermediate openings at release as well as the held cube width.
    widths = (11, 14, 16, 22) if placing else (11, 14, 24)
    if opening is not None:
        if not abs(opening - OPEN_MM) <= .6:
            raise ValueError("Invalid open jaw width")
        widths = sorted({*widths, opening/2, 35})
    if transit:
        widths = (16, 22, 24, 35, OPEN_MM/2)
    for start, end in pairwise(path):
        if opening is not None:
            # Check the configured opening as well as the original full-width envelope.
            if samples is None:
                gap, z = scene.check(start, end)
                if not (gap > .004 and z + .009 > (.055 if transit else .002)):
                    raise RuntimeError("Insufficient modeled link or table clearance")
            gap, z = scene.check(start, end, samples=samples, walls=walls,
                                 half_width=opening / 2000)
        else:
            gap, z = scene.check(start, end, samples=samples)
        if not (gap > .004 and z + .009 > (.055 if transit else .002)):
            raise RuntimeError("Insufficient modeled link or table clearance")
        for q in (np.linspace(start, end, 101) if samples is None else samples):
            wrist = fk(q)
            for finger, sign in ((6, 1), (7, -1)):
                a, b = scene.frames[finger]
                for half_mm in widths:
                    shift = np.eye(4)
                    shift[2, 3] = sign * half_mm / 1000
                    pose = wrist @ a @ shift @ b
                    transform = coal.Transform3s(pose[:3, :3], pose[:3, 3])
                    for wall in walls:
                        distance = coal.distance(
                            scene.shapes[finger+1], transform, wall, coal.Transform3s(),
                            coal.DistanceRequest(), coal.DistanceResult())
                        if not distance > .004:
                            raise RuntimeError("Insufficient modeled finger/bin clearance")
