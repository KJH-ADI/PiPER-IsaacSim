"""Read collision vertices to check physical-model clearance from measured sim joints."""

import numpy as np
from pxr import Usd, UsdGeom
from .mirror_kinematics import frame


class GripperGeometry:
    def __init__(self, stage, ik):
        self.ik = ik
        self.fingers = []
        cache = UsdGeom.XformCache()
        for i in [7, 8]:
            root = stage.GetPrimAtPath(f"/World/Piper/link{i}")
            inv = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(root)).T)
            points = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh) and "/collisions/" in str(prim.GetPath()):
                    a = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    m = inv @ np.array(cache.GetLocalToWorldTransform(prim)).T
                    points.append(np.c_[a, np.ones(len(a))] @ m.T)
            j = stage.GetPrimAtPath(f"/World/Piper/joints/joint{i}")
            axis = np.array(
                {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[
                    j.GetAttribute("physics:axis").Get()
                ]
            )
            self.fingers.append(
                (
                    np.array(frame(j, 0)).T,
                    np.linalg.inv(np.array(frame(j, 1)).T),
                    axis,
                    np.concatenate(points),
                )
            )

    def vertices(self, arm_q, grip_q):
        end = self.ik.fk(arm_q)
        result = []
        for value, (a, b, axis, points) in zip(grip_q, self.fingers):
            motion = np.eye(4)
            motion[:3, 3] = axis * value
            result.append((points @ (end @ a @ motion @ b).T)[:, :3])
        return np.concatenate(result)
