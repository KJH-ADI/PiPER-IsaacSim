"""Rebuild the two synthetic PNG strips. No robot, camera, or simulator."""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample"


def main():
    task = json.loads((HERE.parent / "gui/src/config/task.json").read_text())
    scene = json.loads((SAMPLE / "scene.json").read_text())
    fx, fy, cx, cy = task["fx_fy_cx_cy"]
    x, y, angle = scene["reference_xy_mm_yaw_deg"]
    side = task["side_mm"]
    camera = np.array(scene["camera_to_base_m"])
    top = task["center_z_mm"] + side / 2
    corners = cv2.boxPoints(((x, y), (side, side), angle))
    local = (np.c_[corners, np.full(4, top)] - camera[:3, 3]*1000) @ camera[:3, :3]
    uv = local[:, :2] / local[:, 2:] * [fx, fy] + [cx, cy]
    plane = round(camera[2, 3]*1000 - top + side)
    colors, depths = [], []
    for i, shift in enumerate([0, .2, -.25, .1, -.1]):
        mask = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(uv + [shift, -shift]).astype(np.int32), 1)
        image = np.full((480, 640, 3), (164, 183, 204), np.uint8)
        image[mask == 1] = (79, 160 + i, 32)  # OpenCV BGR
        depth = np.full(mask.shape, plane, np.uint16)
        depth[mask == 1] = round(plane - side) + i % 3 - 1
        colors.append(image)
        depths.append(depth)
    for name, frames in [('rgb', colors), ('depth_mm', depths)]:
        ok, png = cv2.imencode(".png", np.vstack(frames))
        if not ok:
            raise OSError(name)
        (SAMPLE / (name + '.png')).write_bytes(png.tobytes())


if __name__ == '__main__':
    main()
