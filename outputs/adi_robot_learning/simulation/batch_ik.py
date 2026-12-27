"""Batched PiPER IK derived from the six revolute axes in the local USD, no device I/O."""

import numpy as np
from scipy.spatial.transform import Rotation


class BatchIK:
    """Solve for (x,y,z,yaw) on the wrist-down branch, without using object state."""

    def __init__(self, ik):
        self.base = ik.base
        self.joints = ik.frames
        self.lower, self.upper = ik.bounds
        if not all(np.array_equal(z, [0, 0, 1]) for _, _, z in self.joints):
            raise ValueError("unexpected rotation axis")
        self.wrist = (
            Rotation.from_euler("y", -20, degrees=True).as_matrix()
            @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
            @ np.diag([1.0, -1.0, -1.0])
        )
        self.neutral = ik.solve(
            [0.30, -0.13, 0.065], np.deg2rad([0, 90, -50, 0, 50, 0]), self.wrist
        )
        self.max_error = 0.0
        self.min_margin = float("inf")

    def fk(self, q):
        n = len(q)
        t = np.broadcast_to(self.base, (n, 4, 4))
        origins = np.empty((n, 6, 3))
        axes = np.empty_like(origins)
        c, s = np.cos(q), np.sin(q)
        for i, (a, b, _) in enumerate(self.joints):
            link = t @ a
            origins[:, i] = link[:, :3, 3]
            axes[:, i] = link[:, :3, 2]
            x = link[:, :3, 0].copy()
            y = link[:, :3, 1].copy()
            link[:, :3, 0] = x * c[:, i, None] + y * s[:, i, None]
            link[:, :3, 1] = y * c[:, i, None] - x * s[:, i, None]
            t = link @ b
        xyz = t[:, :3, 3] + 0.13503 * t[:, :3, 2]
        jacobian = np.concatenate(
            [np.cross(axes, xyz[:, None] - origins), axes], axis=2
        )
        return xyz, t[:, :3, :3], jacobian.swapaxes(1, 2)

    def solve(self, xyzyaw):
        vals = np.asarray(xyzyaw, dtype=np.float64)
        if vals.ndim != 2 or vals.shape[1] != 4 or not np.isfinite(vals).all():
            raise ValueError("expected N by 4 finite tip and yaw targets")
        r = Rotation.from_euler("z", vals[:, 3:4]).as_matrix() @ self.wrist
        q = np.tile(self.neutral, (len(vals), 1))
        # Newton iterations on the full world-space geometric Jacobian.
        for step in range(12):
            xyz, rot, j = self.fk(q)
            angle = Rotation.from_matrix(r @ rot.swapaxes(1, 2)).as_rotvec()
            err = np.concatenate([vals[:, :3] - xyz, angle], axis=1)
            if np.max(np.abs(err)) < 2e-7:
                break
            delta = np.linalg.solve(j, err[:, :, None])[:, :, 0]
            scale = np.maximum(1, np.max(np.abs(delta), axis=1, keepdims=True) / 0.65)
            q += delta / scale
        else:
            raise ValueError(f"PiPER IK did not converge: {np.abs(err).max():.6f}")
        self.max_error = max(
            self.max_error, float(np.linalg.norm(xyz - vals[:, :3], axis=1).max())
        )
        margin = np.minimum(q - self.lower, self.upper - q)
        if margin.min() < 0.005:
            bad = margin.min(axis=1).argmin()
            raise ValueError(
                f"joint margin {margin.min():.5f}, target {vals[bad]}, q {q[bad]}"
            )
        self.min_margin = min(self.min_margin, float(margin.min()))
        return q
