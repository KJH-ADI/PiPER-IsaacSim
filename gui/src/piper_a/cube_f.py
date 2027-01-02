"""F · 정지한 RGB-D 카메라에서 단층 25 mm 큐브의 윗면 검출."""

import math
from collections import deque
from statistics import median

import cv2
import numpy as np


# 작업대의 깊이 역수에 평면을 맞추고 물체 점을 반복 제거한다.
def planeA(z, ray):
    # Fit inverse depth in image space, iteratively trim foreground.
    r = ray[::7, ::7].reshape(-1, 3)
    d = z[::7, ::7].ravel()
    ok = (d > 180) & (d < 950)
    for tol in (30, 12, 6, 5):
        if ok.sum() < 0.25 * len(r):
            return
        m = np.linalg.lstsq(r[ok], 1 / d[ok], rcond=None)[0]
        ok = (d > 180) & (d < 950) & (np.abs((r @ m) * d - 1) < tol * np.linalg.norm(m))
    if ok.sum() < 0.35 * len(r):
        return
    return -m / np.linalg.norm(m), 1 / np.linalg.norm(m)


angles = np.arange(-45, 45)
offset = np.array([cv2.boxPoints(((0.0, 0.0), (0.025, 0.025), int(a))) for a in angles])
t = np.linspace(0.07, 0.93, 16, dtype="f")[None, None, :, None]


def project(center, rot, K, T, side=25):
    ray = T[:3, :3] @ np.r_[(np.asarray(center) - K[2:]) / K[:2], 1]
    xy = ray[:2] * ((0.025 - T[2, 3]) / ray[2])
    corners = cv2.boxPoints((tuple(xy), (side * 0.001,) * 2, float(rot)))
    q = (np.c_[corners, np.full(4, 0.025)] - T[:3, 3]) @ T[:3, :3]
    return np.rint(q[:, :2] / q[:, 2:] * K[:2] + K[2:]).astype(int).tolist()


def fit_rgb(rgb, K, T, objs):
    """정사각형을 영상에 투영해 RGB 경계와 가장 잘 맞는 중심·각도·변 길이를 찾는다."""
    edges = cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.65), 25, 65)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    result = []
    for o in objs:
        ray = T[:3, :3] @ np.r_[(np.array(o["center"]) - K[2:]) / K[:2], 1]
        center = ray[:2] * ((0.025 - T[2, 3]) / ray[2])

        def fit(a, dx, dy, scales, center=center):
            ids, sc = np.meshgrid(a, scales)
            ids = ids.ravel()
            sc = sc.ravel()
            xy = offset[ids] * (sc[:, None, None] / 25) + center
            q = (
                np.concatenate((xy, np.full((*xy.shape[:2], 1), 0.025)), axis=2)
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
        ix, ds, cost, supp, _, side = fit(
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
            and abs((rot - o["yaw"] + 45) % 90 - 45) < 28
        )
        if good:
            ctr = (np.array(o["center"]) + ds).tolist()
            result.append(
                dict(
                    o,
                    used=True,
                    center=ctr,
                    poly=project(ctr, rot, K, T, side),
                    yaw=rot,
                    side=float(side),
                )
            )
        else:
            result.append(dict(o, used=False))
    return result


def fuse(buf, K, T):
    """5장 중 최소 3장에서 관측된 후보만 남기고 90도 대칭을 고려해 통합한다."""
    groups = []
    for _, objs in reversed(buf):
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
        pts = [o for o in g if o["used"]]
        if len(pts) < 2:
            pts = g
        ctr = np.median([o["center"] for o in pts], 0).tolist()
        a = np.array([o["yaw"] for o in pts])
        ref = np.angle(np.exp(1j * np.deg2rad(a * 4)).sum()) * 45 / np.pi
        ang = float(ref + np.median((a - ref + 45) % 90 - 45))
        s = float(median(o["side"] for o in pts))
        result.append(
            {
                "center": ctr,
                "yaw": ang,
                "side": s,
                "poly": project(ctr, ang, K, T, s),
                "votes": len(g),
                "used": sum(o["used"] for o in g) >= 2,
            }
        )
    return result


def proposals(k, z, rgb, T, X, Y, colors=None):
    """높이 15~36 mm 영역을 RGB 경계로 나눈 뒤 윗면의 크기와 모양을 검사한다."""
    n = T[2, :3]
    h = (cv2.medianBlur(z, 5) * (X * n[0] + Y * n[1] + n[2]) + T[2, 3]) * 1000
    mask = np.uint8((h > 15) & (h < 36))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    edge = cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.7), 16, 42)
    inside = mask & (1 - cv2.dilate(edge, np.ones((3, 3), "uint8")) // 255)

    def plane(p):
        q = np.c_[(p - k[2:]) / k[:2], np.ones(len(p))] @ T[:3, :3].T
        return (q[:, :2] * ((0.025 - T[2, 3]) / q[:, 2:]) * 1000).astype("f")

    def pixel(p):
        q = np.r_[np.array(p) / 1000, 0.025 - T[2, 3]] @ T[:3, :3]
        return q[:2] / q[2] * k[:2] + k[2:]

    regions = cv2.findContours(
        cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((5, 5), "uint8")),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[0]
    objs = []
    for c0 in regions:
        if cv2.contourArea(c0) < 260:
            continue
        xy = plane(c0[:, 0])
        rect = cv2.minAreaRect(xy)
        a, b = sorted(rect[1])
        if not (
            12 < a and b < 34 and a / b > 0.55 and cv2.contourArea(xy) > 0.48 * a * b
        ):
            continue
        ctr = pixel(rect[0])
        u, v = np.rint(ctr).astype(int)
        if not (
            6 < u < 634
            and 6 < v < 474
            and mask[v - 6 : v + 7, u - 6 : u + 7].mean() > 0.55
        ):
            continue
        objs.append(
            {
                "center": ctr.tolist(),
                "yaw": rect[2],
                "poly": project(ctr, rect[2], k, T),
                "side": 25,
            }
        )
    good = []
    for o in fit_rgb(rgb, k, T, objs):
        x, y = np.rint(o["center"]).astype(int)
        if (
            not (0 <= x < 640 and 0 <= y < 480)
            or not o["used"]
            or not 19 < h[y, x] < 32
        ):
            continue
        if any(math.dist(o["center"], p["center"]) < 30 for p in good):
            continue
        good.append(o)
    raw_height = (z * (X * n[0] + Y * n[1] + n[2]) + T[2, 3]) * 1000
    for candidate in color_silhouettes(rgb, k, T, raw_height, colors):
        if all(math.dist(candidate["center"], p["center"]) >= 30 for p in good):
            good.append(candidate)
    return good


def color_regions(rgb):
    """Independent masks keep neighbouring colors separate."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for name, low, high in (("Red", 0, 10), ("Yellow", 23, 38),
                            ("Green", 39, 87), ("Blue", 88, 133)):
        mask = cv2.inRange(hsv, (low, 105, 68), (high, 255, 255))
        if name == "Yellow":
            # Yellow reflections on wood can join the cube during auto-exposure.
            vivid = cv2.inRange(hsv, (low, 155, 125), (high, 255, 255))
            if cv2.countNonZero(vivid) >= 450:
                mask = vivid
        if name == "Red":
            r, g, b = cv2.split(rgb.astype(np.int16))
            mask = np.uint8((r > 75) & (r - g > 48) & (r - b > 42) & (r > 1.55 * g))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 450 < area < 6500:
                continue
            x, y, w, height = cv2.boundingRect(contour)
            if not (0.42 < w / height < 1.65 and area > 0.52 * w * height):
                continue
            yield name, contour, (x, y, w, height)


def color_silhouettes(rgb, k, T, h, regions=None):
    """Fit 25 mm cube outlines. Color alone never supplies a 3D goal."""

    def uv(points):
        q = (points - T[:3, 3]) @ T[:3, :3]
        return q[..., :2] / q[..., 2:] * k[:2] + k[2:]

    for name, contour, bounds in (color_regions(rgb) if regions is None else regions):
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour.astype('f'))
        if area < 0.91 * cv2.contourArea(hull):
            continue
        # The silhouette centre is near mid-height, not on the top face.
        lo, hi = hull.min(axis=0)[0], hull.max(axis=0)[0]
        mid = (lo + hi) / 2
        ray = T[:3, :3] @ np.r_[(mid - k[2:]) / k[:2], 1]
        if ray[2] >= -0.1:
            continue
        center = ray[:2] * ((0.0125 - T[2, 3]) / ray[2])
        # Match all eight projected corners, including the visible side faces.
        vertices = np.empty((len(angles), 8, 3))
        vertices[:, :, :2] = center + np.tile(offset, (1, 2, 1))
        vertices[:, :4, 2] = 0.025
        vertices[:, 4:, 2] = 0
        pixels = uv(vertices)
        shifts = mid - (pixels.min(1) + pixels.max(1)) / 2
        scores = []
        for points in (pixels + shifts[:, None]).astype('f'):
            poly = cv2.convexHull(points)
            common = cv2.intersectConvexConvex(poly, hull)[0]
            scores.append(common / (cv2.contourArea(poly) + cv2.contourArea(hull) - common))
        i = int(np.argmax(scores))
        yaw = int(angles[i])
        other = np.abs((angles - yaw + 45) % 90 - 45) >= 15
        margin = scores[i] - np.max(np.asarray(scores)[other])
        # A distinct orientation can tolerate a few missing boundary pixels.
        if margin < 0.018 or scores[i] < (0.875 if margin >= 0.075 else 0.91):
            continue
        top = uv(np.r_[center, 0.025]) + shifts[i]
        x, y = np.rint(top).astype(int)
        if not (5 <= x < 635 and 5 <= y < 475):
            continue
        patch = h[y-8:y+9, x-8:x+9]
        # Missing depth is not a measured height. Require independent support
        # here and the full inset top-face check in detect.proposals.
        valid = patch[patch < T[2, 3] * 1000 - 1]
        if len(valid) < 50 or np.mean(np.abs(valid - 25) < 6) < 0.75:
            continue
        yield dict(used=True, center=top.tolist(), yaw=yaw, side=25, poly=project(top, yaw, k, T))


class CubeF:
    """카메라 한 대당 인스턴스 하나. roi는 전체 영상에서 640×480 영역의 좌상단."""

    def __init__(self, roi=(450, 225)):
        self.x, self.y = roi
        if min(roi) < 0:
            raise ValueError("ROI 좌상단 좌표를 확인하세요")
        self.buf = deque(maxlen=5)
        self.K = None

    def reset(self):
        """카메라 또는 물체가 움직인 후 호출한다."""
        self.buf.clear()

    def update(self, rgb, depth, K, stamp_ms, *, scale=1.0):
        """RGB uint8, 정렬된 깊이, [fx,fy,cx,cy], 촬영시각(ms), 깊이 단위당 미터.
        결과 center, poly는 전체 영상 기준 픽셀. yaw는 테이블 평면 기준 도 단위.
        """
        x, y = self.x, self.y
        if (
            rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.shape[:2] != depth.shape
            or rgb.shape[0] < y + 480
            or rgb.shape[1] < x + 640
        ):
            self.reset()
            raise ValueError("RGB와 정렬 깊이의 크기 또는 ROI 확인 필요")
        k = np.asarray(K, dtype=float) - [0, 0, x, y]
        if (
            k.shape != (4,)
            or not np.isfinite(k).all()
            or min(k[:2]) <= 0
            or not 0 < scale
            or not np.isfinite([stamp_ms, scale]).all()
        ):
            self.reset()
            raise ValueError("카메라 내부 파라미터, 시간, 깊이 단위 확인 필요")
        if not np.array_equal(k, self.K):
            self.reset()
            self.K = k
            Y, X = np.mgrid[:480, :640].astype("f")
            X = (X - np.float32(k[2])) / np.float32(k[0])
            Y = (Y - np.float32(k[3])) / np.float32(k[1])
            self.ray = np.stack([X, Y, np.ones_like(X)], -1)
        if self.buf and not 0 < stamp_ms - self.buf[-1][0] < 300:
            self.reset()
        z = (depth[y : y + 480, x : x + 640] * scale).astype("f")
        z[~np.isfinite(z)] = 0
        plane = planeA(cv2.medianBlur(z * 1000, 5), self.ray)
        if plane is None:
            self.reset()
            return {"status": "no_table", "cubes": []}
        n, d = plane
        e = np.cross(n, [0, 1, 0])
        if np.linalg.norm(e) < 1e-6:
            self.reset()
            return {"status": "no_table", "cubes": []}
        e /= np.linalg.norm(e)
        T = np.eye(4)
        T[:3, :3] = [e, np.cross(n, e), n]
        T[2, 3] = d / 1000
        objs = proposals(
            k, z, rgb[y : y + 480, x : x + 640], T, self.ray[:, :, 0], self.ray[:, :, 1]
        )
        self.buf.append((float(stamp_ms), objs))
        if len(self.buf) < 5:
            return {"status": "warming_up", "cubes": []}
        cubes = fuse(self.buf, k, T)
        for obj in cubes:
            for field in ["center", "poly"]:
                obj[field] = (np.array(obj[field]) + [x, y]).tolist()
        return {"status": "ready", "cubes": cubes}
