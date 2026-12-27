"""Paired descriptive statistics for a repeated common-pose experiment."""

from statistics import NormalDist
import numpy as np


def wilson(hits, n, confidence=0.95):
    if n <= 0 or not 0 <= hits <= n or not 0 < confidence < 1:
        raise ValueError("invalid binomial count or confidence level")
    z = NormalDist().inv_cdf((1 + confidence) * 0.5)
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 0.0 if hits == 0 else float(center - radius), 1.0 if hits == n else float(
        center + radius
    )


def checked(x):
    x = np.asarray(x)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isin(x, [0, 1]).all():
        raise ValueError("expected a nonempty seed by pose binary matrix")
    return x.astype("i1")


def effect(a, b, seed=52025, draws=10000):
    """Resample entire matched rows and matched columns, preserving dependencies."""
    a, b = checked(a), checked(b)
    if a.shape != b.shape or draws < 100:
        raise ValueError("incompatible paired data")
    difference = a - b
    seeds, poses = difference.shape
    rng = np.random.default_rng(seed)
    lows = []
    # Always use the same draws for every comparison of the same dimensions.
    for i in range(0, draws, 250):
        n = min(250, draws - i)
        rows = rng.integers(0, seeds, size=(n, seeds, 1))
        cols = rng.integers(0, poses, size=(n, 1, poses))
        sample = difference[rows, cols]
        lows.extend(sample.mean(axis=(1, 2)))
    low, high = np.quantile(lows, [0.025, 0.975])
    return dict(
        delta_pp=float(difference.mean() * 100),
        low_pp=float(low * 100),
        high_pp=float(high * 100),
        by_seed_pp=(difference.mean(axis=1) * 100).tolist(),
        wins=(difference == 1).sum(1).tolist(),
        losses=(difference == -1).sum(1).tolist(),
        ties=(difference == 0).sum(1).tolist(),
    )


def stats(a):
    x = checked(a)
    scores = x.mean(1) * 100
    return dict(
        by_seed=x.sum(1).tolist(),
        n=x.shape[1],
        mean_pct=float(scores.mean()),
        min_pct=float(scores.min()),
        max_pct=float(scores.max()),
        sd_pp=float(scores.std(ddof=1)) if len(scores) > 1 else None,
        all_models_pass=int(x.all(0).sum()),
        no_model_pass=int((~x.any(0)).sum()),
    )


def physical(states, velocity, forces, success):
    """Diagnostics only. Measure the actual time when both fingers stop supporting the box."""
    t = states[:, success].astype("f8")
    f = forces[:, success, :2]
    vel = velocity[:, success]
    n = t.shape[1]
    if not n:
        return {}
    if not (f[432].min(1) > 0.02).all() or not (f[480].max(1) < 0.02).all():
        raise ValueError("invalid contact at a release boundary")
    # First instant after the last finger force >= 0.02 N during the opening phase.
    index = 481 - np.argmax((f[432:481].max(2) >= 0.02)[::-1], axis=0)
    if not ((index > 432) & (index <= 480)).all():
        raise ValueError("release not recorded")
    case = np.arange(n)
    q = t[index, case, 11:15]
    x, y, z, w = q.T
    extent = 0.020 * (
        np.abs(2 * (x * z - w * y))
        + np.abs(2 * (y * z + w * x))
        + np.abs(1 - 2 * (x * x + y * y))
    )
    heights = (t[index, case, 10] - extent - 0.008) * 1000
    gaps = (t[index, case, 6] - t[index, case, 7]) * 1000
    # All time and height diagnostics are conditional on a completed placement.
    return dict(
        contact_free_ms=(index - 432) * 1000 / 120,
        at_free_bottom_mm=heights,
        at_free_gap_mm=gaps,
        at_free_vz_mm_s=vel[index, case, 2] * 1000,
        final_speed_mm_s=np.linalg.norm(vel[-1, :, :3], axis=1) * 1000,
        rest_peak_mm_s=np.linalg.norm(vel[-120:, :, :3], axis=2).max(0) * 1000,
        rest_peak_spin=np.linalg.norm(vel[-120:, :, 3:], axis=2).max(0),
        grip_force_min_n=f[144].min(1),
        lateral_error_mm=np.linalg.norm(t[-1, :, 8:10] - [0.30, 0.13], axis=1) * 1000,
    )


def summary(x):
    x = np.asarray(x, dtype="f8")
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("invalid metric")
    lo, med, p95, hi = np.quantile(x, [0, 0.5, 0.95, 1])
    return dict(
        count=len(x),
        mean=float(x.mean()),
        min=float(lo),
        median=float(med),
        p95=float(p95),
        max=float(hi),
    )


def pose_bins(poses):
    x, y, a = np.asarray(poses, dtype="f8").T
    out = {}
    for name, values, edges in (
        ("angle_deg", np.abs(np.rad2deg(a)), [0, 10, 20, 30, 40]),
        ("dx_mm", x * 1000, [-40, -20, 0, 20, 40]),
        ("dy_mm", y * 1000, [-45, -22.5, 0, 22.5, 45]),
    ):
        i = np.searchsorted(edges[1:-1], values, side="right")
        for k, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            out[(name, low, high)] = i == k
    return out
