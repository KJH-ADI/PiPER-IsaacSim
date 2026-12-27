"""Quintic Cartesian timing, continuous joint interpolation and measured limits.
Not a Ruckig implementation; no claim of time optimality or collision-free planning.
"""

import numpy as np
from scipy.interpolate import CubicSpline


def plan(ik, start, target, q, rotation, seconds, dt=1 / 120, limits=(1.5, 3.0, 35.0)):
    start = np.asarray(start)
    target = np.asarray(target)
    count = max(12, int(seconds * 30))
    u = np.linspace(0, 1, count + 1)
    blend = 10 * u**3 - 15 * u**4 + 6 * u**5
    anchors = [q.copy()]
    for a in blend[1:]:
        q = ik.solve(start + (target - start) * a, q, rotation)
        anchors.append(q.copy())
    spline = CubicSpline(
        u, np.array(anchors), bc_type=((1, np.zeros(6)), (1, np.zeros(6)))
    )
    # Scaling time preserves path. Check spline derivatives densely including knot boundaries.
    dense = np.unique(
        np.r_[
            np.linspace(0, 1, 2001), u, np.maximum(u - 1e-8, 0), np.minimum(u + 1e-8, 1)
        ]
    )
    scales = [
        np.max(np.abs(spline(dense, n))) / (limit * seconds**n)
        for n, limit in enumerate(limits, 1)
    ]
    scale = max(1.0, scales[0], scales[1] ** 0.5, scales[2] ** (1 / 3))
    duration = seconds * scale * 1.01
    n = int(np.ceil(duration / dt))
    duration = n * dt
    samples = spline(np.arange(1, n + 1) / n)
    metrics = {
        name: float(np.max(np.abs(spline(dense, i))) / duration**i)
        for i, name in enumerate(
            ["max_velocity_rad_s", "max_acceleration_rad_s2", "max_jerk_rad_s3"], 1
        )
    }
    return samples, {"duration_s": duration, "requested_s": seconds, **metrics}
