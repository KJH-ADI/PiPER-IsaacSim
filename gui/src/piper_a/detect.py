"""F_detector/cube_f.py adapted to the calibrated PiPER wrist and robot base."""
import math

import cv2
import numpy as np

from .settings import CONFIG, SIDE, Z

MARKS = np.asarray(CONFIG["tape_xy_mm"]) / 1000
TABLE = Z - SIDE / 2
FRAMES = 5

angles = np.arange(-45, 45)
offset = np.array([cv2.boxPoints(((0.0, 0.0), (SIDE, SIDE), int(a))) for a in angles])
t = np.linspace(0.07, 0.93, 16, dtype="f")[None, None, :, None]


def fit_rgb(rgb, K, T, objs):
    """정사각형을 영상에 투영해 RGB 경계와 가장 잘 맞는 중심·각도·변 길이를 찾는다."""
    edges = cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.65), 25, 65)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    result = []
    for o in objs:
        ray = T[:3, :3] @ np.r_[(np.array(o["center"]) - K[2:]) / K[:2], 1]
        center = ray[:2] * ((SIDE - T[2, 3]) / ray[2])

        def fit(a, dx, dy, scales, center=center):
            ids, sc = np.meshgrid(a, scales)
            ids = ids.ravel()
            sc = sc.ravel()
            xy = offset[ids] * (sc[:, None, None] / 25) + center
            q = (
                np.concatenate((xy, np.full((*xy.shape[:2], 1), SIDE)), axis=2)
                - T[:3, 3]
            ) @ T[:3, :3]
            poly = (q[:, :, :2] / q[:, :, 2:] * K[:2] + K[2:]).astype("f")
            pts = (
                poly[:, :, None, :] * (1 - t)
                + np.roll(poly, -1, axis=1)[:, :, None, :] * t
            )
            shifts = np.array([(x, y) for x in dx for y in dy], "f")
            pix = (pts[None] + shifts[:, None, None, None, :]).reshape(
                len(shifts) * len(ids), -1, 2
            )
            err = cv2.remap(
                dist,
                pix,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=10,
            ).reshape(len(shifts), len(ids), 4, -1)
            loss = (
                np.minimum(err, 4).mean((2, 3))
                + 0.018 * np.linalg.norm(shifts, axis=1)[:, None]
                + 0.05 * np.abs(sc - 25)[None]
            )
            j, i = np.unravel_index(loss.argmin(), loss.shape)
            alt = loss[:, abs((ids - ids[i] + 45) % 90 - 45) > 14]
            return (
                ids[i],
                shifts[j],
                loss[j, i],
                (err[j, i] < 2.4).mean(1),
                alt.min() - loss[j, i] if alt.size else 0,
                sc[i],
            )

        i, sh, _, _, margin, _ = fit(
            np.arange(0, 90, 3), range(-6, 7, 3), range(-6, 7, 3), [25]
        )
        ix, ds, cost, supp, _, _ = fit(
            (i + np.arange(-4, 5)) % 90,
            sh[0] + np.arange(-2, 3),
            sh[1] + np.arange(-2, 3),
            [24, 25, 26],
        )
        rot = int(angles[ix])
        good = bool(
            (supp > 0.55).sum() >= 3
            and cost < 1.65
            and margin > 0.09
            and np.linalg.norm(ds) < 8
        )
        if good:
            result.append(dict(center=np.array(o["center"]) + ds, yaw=rot, cost=cost))
    return result


def fuse(buf, sides=None):
    """Require three independent votes and respect 90-degree symmetry."""
    groups = []
    for objs in reversed(buf):
        seen = set()
        for o in objs:
            d, j = min(
                (
                    (math.dist(o["center"], g[0]["center"]), i)
                    for i, g in enumerate(groups)
                    if i not in seen
                ),
                default=(999, -1),
            )
            if d > 18:
                j = len(groups)
                groups.append([])
            groups[j].append(o)
            seen.add(j)
    result = []
    for g in groups:
        if len(g) < 3:
            continue
        ctr = np.median([o["center"] for o in g], 0)
        a = np.array([o["yaw"] for o in g])
        ref = np.angle(np.exp(1j * np.deg2rad(a * 4)).sum()) * 45 / np.pi
        ang = ref + np.median((a - ref + 45) % 90 - 45)
        if sides is not None:
            sides.append(float(np.median([o.get("side",25) for o in g])))
        result.append((ctr, (ang + 45) % 90 - 45))
    return result


def rgb_candidates(rgb, k, T, roi):
    """Seed a top square from either its outline or the full cube silhouette."""
    blurred = cv2.GaussianBlur(rgb, (3, 3), .7)
    seeds = []
    for low, high in ((30, 80), (80, 200), (12, 32)):
        edges = cv2.Canny(blurred, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (15 <= w <= 95 and 10 <= h <= 105 and roi[y+h//2, x+w//2]):
                continue
            if cv2.contourArea(contour) < max(150, .35*w*h):
                continue
            mid = np.array([x+(w-1)/2, y+(h-1)/2])
            ray = T[:3, :3] @ np.r_[(mid-k[2:])/k[:2], 1.]
            for height in (SIDE, SIDE/2):
                xy = ray[:2] * ((height-T[2, 3])/ray[2])
                q = np.r_[xy, SIDE-T[2, 3]] @ T[:3, :3]
                center = q[:2]/q[2]*k[:2]+k[2:]
                if not any(math.dist(center, p["center"]) < 3 for p in seeds):
                    seeds.append(dict(center=center))
    return seeds


def proposals(k, z, rgb, T, X, Y, roi, *, depth_first=False, colors=None):
    if depth_first:
        from .cube_f import proposals as detect_f
        from .cube_f import color_regions
        if colors is None:
            colors = list(color_regions(rgb))
        matches = detect_f(k,z,rgb,T,X,Y,colors)
        seeds = []
        # Lift the silhouette midpoint to the top plane before fitting RGB edges.
        # All fitted faces still pass the per-frame depth test below.
        for _, _, (x, y, w, height) in colors:
            if not roi[y + height//4, x + w//2]:
                continue
            mid = np.array([x+(w-1)/2, y+(height-1)/2])
            ray = T[:3,:3] @ np.r_[(mid-k[2:])/k[:2], 1.]
            xy = ray[:2] * ((SIDE/2-T[2,3])/ray[2])
            q = np.r_[xy, SIDE-T[2,3]] @ T[:3,:3]
            center = q[:2]/q[2]*k[:2]+k[2:]
            if not any(math.dist(center,o["center"]) < 20 for o in matches):
                seeds.append(dict(center=center))
        if seeds:
            matches.extend(fit_rgb(rgb, k, T, seeds))
    else:
        seeds = rgb_candidates(rgb, k, T, roi)
        matches = fit_rgb(rgb, k, T, seeds)
    n = T[2, :3]
    h = (z * (X*n[0] + Y*n[1] + n[2]) + T[2, 3]) * 1000
    good = []
    for obj in sorted(matches, key=lambda o: o.get("cost",0)):
        center = obj["center"]
        u, v = np.rint(center).astype(int)
        if not (0 <= u < 640 and 0 <= v < 480 and roi[v, u]):
            continue
        ray = T[:3, :3] @ np.r_[(center-k[2:])/k[:2], 1.]
        xy = ray[:2] * ((SIDE-T[2, 3])/ray[2])
        corners = xy + offset[obj["yaw"]+45] * .85
        q = np.c_[corners, np.full(4, SIDE-T[2, 3])] @ T[:3, :3]
        uv = np.rint(q[:, :2]/q[:, 2:]*k[:2]+k[2:]).astype(np.int32)
        mask = np.zeros(z.shape, np.uint8)
        cv2.fillConvexPoly(mask, uv, 1)
        valid = h[(mask != 0) & (z > 0)]
        if len(valid) < max(40, .2*mask.sum()) or np.mean(abs(valid-25) < 6) < .6:
            continue
        if not any(math.dist(center, p["center"]) < 30 for p in good):
            good.append(obj)
    return good


def table_bias(rgb, depth, rays, pose, table_z):
    """Estimate a common inverse-depth offset from independent tabletop samples."""
    expected_inv = rays[:, :, 2] / -table_z
    xy = pose[:2, 3] + rays[:, :, :2] / expected_inv[:, :, None]
    area = np.all((xy > MARKS.min(0)-.025) & (xy < MARKS.max(0)+.025), axis=2)
    offsets = []
    for image, d in zip(rgb, depth):
        valid = area & (d > 0) & (d < 1) & (cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1] < 100)
        residual = expected_inv[valid] - 1 / d[valid]
        sample = residual[np.abs(residual) < .2]
        if len(sample) < max(5000, .6 * len(residual)):
            return None
        lo, mid, hi = np.percentile(sample, [25, 50, 75])
        if hi-lo > .045 or not .045 < mid < .14:
            return None
        offsets.append(mid)
    if np.ptp(offsets) > .02:
        return None
    return float(np.median(offsets))


def estimate(rgb, depth, pose, k, *, pixel_offset=0., depth_first=False, stats=None):
    """One stationary burst of five registered frames, returning base X/Y (m), yaw (deg)."""
    if rgb.shape != (FRAMES, 480, 640, 3) or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:3]:
        raise ValueError("Expected five registered 640x480 RGB8 and depth pairs")
    k = np.asarray(k, float).copy()
    k[2:] -= pixel_offset
    if not np.isfinite(k).all() or min(k[:2]) <= 0 or not np.isfinite(pose).all():
        raise ValueError("Invalid camera calibration")
    # F's local origin is the camera projected onto the table. Axes follow the base.
    T = pose.copy()
    T[:2, 3] = 0
    T[2, 3] -= TABLE
    v, u = np.mgrid[:480, :640].astype("f")
    X, Y = (u-k[2])/k[0], (v-k[3])/k[1]
    rays = np.stack((X, Y, np.ones_like(X)), axis=-1) @ T[:3, :3].T
    xy = pose[:2, 3] + rays[:, :, :2] * ((SIDE-T[2, 3]) / rays[:, :, 2:])
    roi = np.all((xy > MARKS.min(0)-.035) & (xy < MARKS.max(0)+.035), axis=2)
    buf = []
    tracks = []
    # An inlier-only floor test can miss a global shift of more than 8 mm.
    bias = (table_bias(rgb, depth, rays, pose, T[2, 3])
            if depth_first and stats is not None else None)
    table_ok = True
    for color, d in zip(rgb, depth):
        z = np.where(roi & np.isfinite(d) & (d > 0) & (d < 1), d, 0).astype("f")
        if bias is not None:
            z /= 1 + bias * z
        height = z * rays[:, :, 2] + T[2, 3]
        floor = height[(z > 0) & (abs(height) < .008)]
        if len(floor) < 2000 or abs(np.median(floor)) > .004:
            if not depth_first or stats is None:
                raise ValueError("Insufficient or inconsistent table depth")
            table_ok = False
        regions = None
        if depth_first:
            from .cube_f import color_regions
            regions = list(color_regions(color))
            tracks.append([(name, box) for name, _, box in regions
                           if roi[box[1]+box[3]//4, box[0]+box[2]//2]])
        if table_ok:
            buf.append(proposals(k, z, color, T, X, Y, roi, depth_first=depth_first, colors=regions))
    if not table_ok:
        buf = [[] for _ in range(FRAMES)]
    if stats is not None:
        stats["counts"]=[len(v) for v in buf]
        stats["votes"]=[]
    points = []
    sides = []
    if depth_first and stats is not None:
        from .cube_f import project
        stats["faces"] = []
    for center, yaw in fuse(buf, sides):
        ray = T[:3, :3] @ np.r_[(center-k[2:])/k[:2], 1.]
        base = pose[:2, 3] + ray[:2] * ((SIDE-T[2, 3])/ray[2])
        if stats is not None:
            if depth_first:
                stats["faces"].append((np.rint(center).astype(int).tolist(), project(center, yaw, k, T, sides[len(points)]), float(yaw)))
            stats["votes"].append(sum(any(math.dist(o["center"],center)<18 for o in frame) for frame in buf))
        points.append([*base, yaw])
    if depth_first and stats is not None:
        # RGB-only observations belong to the overlay, never to robot targets.
        labels = ["Cube"] * len(points)
        pending = []
        for name, box in tracks[-1]:
            x, y, w, h = box
            if sum(any(n == name and math.dist(b[:2], box[:2]) < 12
                       for n, b in frame) for frame in tracks) < 3:
                continue
            for i, ((u, v), _, _) in enumerate(stats["faces"]):
                if x <= u < x+w and y <= v < y+h:
                    labels[i] = name
                    break
            else:
                pending.append((name, box))
        stats["table_ok"] = table_ok
        stats["bias"] = bias if table_ok else None
        stats["labels"] = labels
        stats["pending"] = pending
        stats["inside"] = [bool(np.all(point[:2] >= MARKS.min(0)-.01) and
                                np.all(point[:2] <= MARKS.max(0)+.01)) for point in points]
    return np.asarray(points, float).reshape(-1, 3)


def report(points):
    print(f"Detected cubes: {len(points)}", flush=True)
    for i, (x, y, yaw) in enumerate(points, 1):
        print(f"Cube {i}: X={x*1000:.2f} mm Y={y*1000:.2f} mm yaw={yaw:.1f} deg", flush=True)
