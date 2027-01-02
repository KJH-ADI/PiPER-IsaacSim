"""Build robot collision hulls from USD and check interpolated joint paths."""
import coal
import numpy as np
from pxr import Usd, UsdGeom
from .settings import SCENE
from pxr import Gf
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
s = Usd.Stage.Open(str(SCENE))
base = '/World/piper_camera/'
cache = UsdGeom.XformCache()


def joint(name):
    j = s.GetPrimAtPath(base + 'joints/' + name)

    def frame(i):
        get = lambda n: j.GetAttribute('physics:local' + n + str(i)).Get()
        return np.array(Gf.Matrix4d(1).SetRotate(Gf.Quatd(get('Rot')).GetNormalized()).SetTranslateOnly(Gf.Vec3d(*get('Pos')))).T
    return (frame(0), np.linalg.inv(frame(1)))
frames = [joint('joint' + str(i)) for i in range(1, 9)] + [joint('camera_link_joint')]
sets = []
for i in range(1, 10):
    link = s.GetPrimAtPath(base + ('link' + str(i) if i < 9 else 'camera_link'))
    cloud = []
    for p in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
        if '/collisions/' not in str(p.GetPath()):
            continue
        if p.IsA(UsdGeom.Mesh):
            pts = np.array(p.GetAttribute('points').Get())
        elif p.IsA(UsdGeom.Cube):
            pts = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * p.GetAttribute('size').Get()
        else:
            continue
        t = np.array(cache.ComputeRelativeTransform(p, link)[0])
        cloud.append(pts @ t[:3, :3] + t[3, :3])
    pts = np.vstack(cloud)
    sets.append(pts[ConvexHull(pts).vertices])


def hull(points):
    v = coal.StdVec_Vec3s()
    for x in points:
        v.append(x)
    return coal.ConvexBase.convexHull(v, True, 'Qt')
basepts = []
arm = s.GetPrimAtPath(base + 'arm_base')
for p in Usd.PrimRange(arm, Usd.TraverseInstanceProxies()):
    if '/collisions/' in str(p.GetPath()) and p.IsA(UsdGeom.Mesh):
        t = np.array(cache.ComputeRelativeTransform(p, arm)[0])
        basepts.extend(np.array(p.GetAttribute('points').Get()) @ t[:3, :3] + t[3, :3])
shapes = [hull(basepts)] + [hull(a) for a in sets]


def check(q0, q1, *, samples=None, walls=(), half_width=.035):
    mins = {}
    zmin = 1.0
    for q in np.linspace(q0, q1, 421) if samples is None else samples:
        T = np.eye(4)
        ts = [coal.Transform3s()]
        for i, (a, b) in enumerate(frames):
            R = np.eye(4)
            if i < 6:
                R[:3, :3] = Rotation.from_euler('z', q[i], degrees=True).as_matrix()
            if i in (6, 7):
                R[2, 3] = half_width if i == 6 else -half_width
            T = (T if i < 6 else wrist) @ a @ R @ b
            if i == 5:
                wrist = T
            zmin = min(zmin, (sets[i] @ T[2, :3] + T[2, 3]).min())
            ts.append(coal.Transform3s(T[:3, :3], T[:3, 3]))
        for shape, transform in zip(shapes[1:], ts[1:], strict=True):
            for wall in walls:
                if not coal.distance(shape, transform, wall, coal.Transform3s(),
                                     coal.DistanceRequest(), coal.DistanceResult()) > .004:
                    raise RuntimeError("Insufficient modeled arm/bin clearance")
        for j in range(2, 10):
            for i in range(min(j - 1, 6)):
                d = coal.distance(shapes[i], ts[i], shapes[j], ts[j], coal.DistanceRequest(), coal.DistanceResult())
                mins[i, j] = min(mins.get((i, j), 10.0), d)
    return (min(mins.values()), zmin)
