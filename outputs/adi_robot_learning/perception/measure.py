"""Color-blind reconstruction in a calibrated, unobstructed virtual tabletop view.
Inputs are only one depth map in metres and its accompanying sRGB image.
"""

import numpy as np
from scipy import ndimage

RES = 800
FOCAL = 1200.0
HEIGHT = 0.85
X0 = 0.30
Y0 = 0.0
PARAMS = dict(
    resolution=[RES, RES],
    focal_pixels=FOCAL,
    principal_point=[RES / 2, RES / 2],
    center_m=[X0, Y0, HEIGHT],
    direction=[0, 0, -1],
    up=[0, 1, 0],
    source="synthetic_axial_depth",
)
PIX = np.arange(RES, dtype=np.float64) + 0.5 - RES / 2


def plane(z, mask):
    if int(mask.sum()) < 200:
        raise ValueError("insufficient depth support")
    q = np.percentile(z[mask], 90)
    top = mask & (abs(z - q) < 0.0012)
    labels, k = ndimage.label(top, structure=np.ones((3, 3)))
    if k < 1:
        raise ValueError("missing planar surface")
    group = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    y, x = np.where(labels == group)
    if len(x) < 200:
        raise ValueError("insufficient flat surface")
    altitude = float(np.median(z[y, x]))
    delta = (HEIGHT - altitude) / FOCAL
    return (
        np.column_stack([X0 + PIX[x] * delta, Y0 - PIX[y] * delta]),
        delta,
        altitude,
        (y, x),
    )


def square(points, pitch):
    center = points.mean(0)
    u = points - center
    # Square symmetry. A centered square has a negative fourth complex moment.
    moment = -np.mean((u[:, 0] + 1j * u[:, 1]) ** 4)
    if abs(moment) < 1e-10:
        raise ValueError("no reliable square axis")
    theta = np.angle(moment) / 4
    # Refine orientation by minimizing the enclosing area near the moment
    # estimate. Robust 0.3% tails suppress isolated outliers at silhouettes.
    for window in (0.045, 0.003):
        angles = theta + np.linspace(-window, window, 29)
        rot = np.exp(-1j * angles)
        views = (u[:, 0] + 1j * u[:, 1])[:, None] * rot
        x, y = views.real, views.imag
        span = lambda a: np.percentile(a, 99.7, axis=0) - np.percentile(a, 0.3, axis=0)
        theta = angles[np.argmin(span(x) * span(y))]
    theta = (float(theta) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    # Make the exactly diagonal case unambiguous under float32 rounding.
    if abs(abs(theta) - np.pi / 4) < 1e-5:
        theta = -np.pi / 4 + 2e-5
    size = pitch * np.sqrt(len(points))
    return size, center, theta


def opening(xy, pitch):
    center = (xy.max(0) + xy.min(0)) / 2
    inner = []
    # Measure inner edges of the opposed rim strips directly. No CAD size input.
    for j in range(2):
        middle = abs(xy[:, 1 - j] - center[1 - j]) < 0.016
        left = xy[middle & (xy[:, j] < center[j]), j]
        right = xy[middle & (xy[:, j] > center[j]), j]
        if min(len(left), len(right)) < 40:
            raise ValueError("incomplete rim")
        inner.append(np.percentile(right, 1) - np.percentile(left, 99) - pitch)
    return inner, center


def measure(depth, rgb):
    if depth.shape != (RES, RES) or rgb.shape != (RES, RES, 3):
        raise ValueError("unexpected camera size")
    z = HEIGHT - depth.astype("f8")
    valid = np.isfinite(z) & (z > 0.015) & (z < 0.14)
    # Two disjoint bench regions, with exactly one item and one destination.
    upper = PIX[:, None] < 0
    points, pitch, alt, block = plane(z, valid & ~upper)
    side, xy, yaw = square(points, pitch)
    rim_points, rim_pitch, rim, bin_top = plane(z, valid & upper)
    (width, depth_m), tray_xy = opening(rim_points, rim_pitch)
    estimate = np.array(
        [side, width, depth_m, rim, xy[0] - 0.300, xy[1] + 0.130, yaw], dtype="f4"
    )
    if not np.isfinite(estimate).all() or abs(side - alt) > 0.006:
        raise ValueError("ambiguous item geometry")
    colors = [np.median(rgb[mask], axis=0).tolist() for mask in (block, bin_top)]
    return estimate, dict(
        cube_top_rgb=colors[0],
        rim_rgb=colors[1],
        cube_pixels=len(points),
        rim_pixels=len(rim_points),
        tray_xy=tray_xy.tolist(),
        top_z=alt,
    )


def deviations(truth, measured):
    err = (measured.astype("f8") - truth[:, :7]) * 1000
    err[:, 6] = np.rad2deg(
        (measured[:, 6].astype("f8") - truth[:, 6] + np.pi / 4) % (np.pi / 2)
        - np.pi / 4
    )
    return np.column_stack([err[:, :4], np.linalg.norm(err[:, 4:6], axis=1), err[:, 6]])


def scores(truth, measured):
    e = abs(deviations(truth, measured))
    return {
        tag: dict(
            mean=float(col.mean()),
            median=float(np.median(col)),
            p95=float(np.percentile(col, 95)),
            max=float(col.max()),
        )
        for tag, col in zip(
            ("side_mm", "width_mm", "depth_mm", "rim_mm", "xy_mm", "yaw_deg"), e.T
        )
    }


def prototypes(records, truth):
    def make(name, index):
        vals = np.array([r[name] for r in records])
        return [
            np.median(vals[truth[:, index] == i], axis=0).tolist() for i in range(8)
        ]

    return dict(cube=make("cube_top_rgb", 10), tray=make("rim_rgb", 11))


def classify(records, refs):
    result = []
    for key, name in (("cube_top_rgb", "cube"), ("rim_rgb", "tray")):
        colors = np.array([r[key] for r in records])
        result.append(
            np.linalg.norm(colors[:, None, :] - np.array(refs[name]), axis=-1).argmin(1)
        )
    return np.stack(result, 1)
