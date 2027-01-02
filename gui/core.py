import env
from piper_a.settings import ROOT, HOME, OPEN_MM, Z, SIDE, CONFIG
from piper_a.targets import checked_plan, preflight, CARRY_Z
from piper_a.model import model
from piper_a.detect import estimate
import numpy as np
import json

LIMITS = np.array(
    json.loads((ROOT / "config/follower.json").read_text())["limits_deg_rad_s"]
)
GEO = model()
MAX_CUBE_YAW = 45.0


def yaw_distance(a, b):
    """Square faces repeat every quarter turn."""
    return abs((a - b + 45) % 90 - 45)


FLOW = [0, 1, "close", 0, 2, "open", 3]
NAMES = ["큐브 위", "집는 위치", "상자 위", "준비 자세"]


def tcp(q):
    m = GEO[1](q)
    return m[:3, 3] + 0.125 * m[:3, 2]


def saved(i):
    with np.load(ROOT / f"samples/{i:02}.npz") as a:
        return tuple(a[k] for k in ("rgb", "depth", "T", "k"))


def compute(point, limits):
    poses, turn, dz = checked_plan(point, GEO, limits)
    return poses, turn, dz


def adjust(poses, idx, xyz, limits):
    result = poses.copy()
    key = list(result)[idx]
    q = result[key]
    if key in ("above_pick", "above_bin"):
        xyz = np.array(xyz, dtype=float, copy=True)
        xyz[2] = CARRY_Z
    goal = GEO[1](q)
    from scipy.optimize import least_squares

    def err(j):
        return np.r_[tcp(j) - xyz, (GEO[1](j)[:3, :3] - goal[:3, :3]).flatten() * 0.1]

    r = least_squares(err, q, bounds=(limits[:, 0], limits[:, 1]), gtol=1e-12)
    if np.linalg.norm(r.fun) > 1e-5:
        raise ValueError("IK 해 없음")
    result[key] = r.x
    preflight(result, limits)
    return result
