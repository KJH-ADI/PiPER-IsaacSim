"""Offline RGB-D detection and a replay of the published V4 poses. No device imports."""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "gui" / "src"
SAMPLE = HERE / "sample"
sys.path.insert(0, str(SRC))

from piper_a.detect import estimate
from piper_a.settings import CONFIG
from pose_file import KEYS, ORDER, parse

CASES = ("ok", "no-depth", "no-grip")


def detect(case):
    scene = json.loads((SAMPLE / "scene.json").read_text(encoding="utf-8"))
    rgb = cv2.imdecode(np.frombuffer((SAMPLE / "rgb.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    mm = cv2.imdecode(np.frombuffer((SAMPLE / "depth_mm.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if (rgb is None or rgb.shape != (2400, 640, 3) or mm is None
            or mm.shape != rgb.shape[:2] or mm.dtype != np.uint16):
        raise ValueError("Expected five 640x480 RGB and 16-bit depth frames in sample/")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(5, 480, 640, 3)
    depth = mm.reshape(5, 480, 640).astype(np.float32) / 1000
    if case == "no-depth":
        depth.fill(0)
    stats = {}
    points = estimate(rgb, depth, np.array(scene["camera_to_base_m"], float),
                      CONFIG["fx_fy_cx_cy"], depth_first=True, stats=stats)
    if not stats["table_ok"]:
        return None
    if (len(points) != 1 or stats["inside"] != [True] or stats["pending"]
            or stats["bias"] is not None or stats["votes"][0] < 4
            or stats["labels"] != [scene["color"]]):
        raise ValueError("Expected one confirmed green cube in the sample")
    x, y, yaw = points[0] * [1000, 1000, 1]
    ref_x, ref_y, ref_yaw = scene["reference_xy_mm_yaw_deg"]
    # Replay only the synthetic scene matching the public poses.json fixture.
    error = math.hypot(x - ref_x, y - ref_y)
    angle_error = abs((yaw - ref_yaw + 45) % 90 - 45)
    if not np.isfinite(points).all() or error > 1 or angle_error > 2:
        raise ValueError("Sample mismatch: refusing to replay unrelated joint targets")
    return dict(x=float(x), y=float(y), yaw=float(yaw), votes=stats["votes"][0],
                error=error, face=stats["faces"][0][1])


def simulate(case="ok"):
    if case not in CASES:
        raise ValueError(case)
    point = detect(case)
    if point is None:
        return dict(status="BLOCKED_DEPTH", point=None, steps=[])
    limits = json.loads((SRC / "config/follower.json").read_text())["limits_deg_rad_s"]
    ranges = [(math.radians(low), math.radians(high)) for low, high, _ in limits]
    poses = parse((SRC / "poses.json").read_text(), ranges)
    steps = []
    # ORDER supplies the five arm moves. Gripper events are mock inputs only.
    for i, (index, label) in enumerate(zip(ORDER, ("approach", "descend", "lift", "carry", "home"), strict=True)):
        q = [v / 1000 for v in poses[index]]
        steps.append(dict(action=label, pose=KEYS[index], q=q, pct=20 if i in (0, 4) else 5))
        if label in ("descend", "carry"):
            action = "close" if label == "descend" else "open"
            steps.append(dict(action=action, pose=KEYS[index], q=q, pct=None))
            if action == "close" and case == "no-grip":
                return dict(status="HOLD_GRIP", point=point, steps=steps)
    return dict(status="REPLAY_COMPLETE", point=point, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="ok")
    parser.add_argument("--html", type=Path, help="Write a self-contained local step viewer")
    args = parser.parse_args()
    result = simulate(args.case)
    print("OFFLINE | synthetic RGB-D | saved poses | no hardware")
    p = result["point"]
    if p:
        print("Green {votes}/5 | X={x:.2f} mm Y={y:.2f} mm yaw={yaw:.1f} deg".format(**p))
    for i, step in enumerate(result["steps"], 1):
        mode = f"MOVE J {step['pct']}%" if step["pct"] else "GRIPPER"
        print(f"{i}/7 {step['action']:9} {mode:10} {step['pose']}")
    print(result["status"])
    if args.html:
        from viewer import render
        if args.html.suffix.lower() != ".html":
            parser.error("--html requires an .html file")
        args.html.write_text(render(result), encoding="utf-8")
        print(args.html)


if __name__ == "__main__":
    main()
