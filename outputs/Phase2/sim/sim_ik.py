"""Offline numerical IK from the USD joint frames. No device interfaces."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import UsdGeom
from .mirror_kinematics import frame


class IK:
    def __init__(self, stage):
        self.frames = []
        lo = []
        hi = []
        self.base = np.array(
            UsdGeom.XformCache().GetLocalToWorldTransform(
                stage.GetPrimAtPath("/World/Piper/arm_base")
            )
        ).T
        for i in range(1, 7):
            j = stage.GetPrimAtPath(f"/World/Piper/joints/joint{i}")
            axis = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[
                j.GetAttribute("physics:axis").Get()
            ]
            self.frames.append(
                (
                    np.array(frame(j, 0)).T,
                    np.linalg.inv(np.array(frame(j, 1)).T),
                    np.array(axis),
                )
            )
            lo.append(j.GetAttribute("physics:lowerLimit").Get())
            hi.append(j.GetAttribute("physics:upperLimit").Get())
        self.bounds = (np.deg2rad(lo), np.deg2rad(hi))

    def fk(self, q):
        t = self.base.copy()
        for angle, (a, b, axis) in zip(q, self.frames):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            t = t @ a @ r @ b
        return t

    def solve(self, tip, q, rotation=None):
        rotation = np.diag([1.0, -1.0, -1.0]) if rotation is None else rotation
        target = np.asarray(tip) - rotation @ np.array([0, 0, 0.13503])

        def error(x):
            t = self.fk(x)
            return np.r_[
                t[:3, 3] - target,
                0.15 * Rotation.from_matrix(rotation.T @ t[:3, :3]).as_rotvec(),
            ]

        fit = least_squares(
            error,
            np.clip(q, self.bounds[0] + 1e-7, self.bounds[1] - 1e-7),
            bounds=self.bounds,
            max_nfev=150,
            gtol=1e-9,
            ftol=1e-9,
            xtol=1e-9,
        )
        if np.linalg.norm(error(fit.x)) > 0.001:
            raise ValueError(f"IK target unreachable: {tip}, residual {error(fit.x)}")
        return fit.x
