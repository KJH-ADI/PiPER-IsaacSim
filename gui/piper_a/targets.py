"""Four fixed joint targets. No simulator ground truth for cube localization."""

import numpy as np
from .settings import HOME, START, CONFIG, Z, OPEN_MM
from .checks import validate

STEPS = (
    ("above_pick", "approach"),
    ("pick", "descend"),
    ("above_pick", "carry1"),
    ("above_bin", "carry2"),
    ("home", "return"),
)


CARRY_Z = Z + 0.100


def plan(point, geometry, limits, *, raise_m=0.0):
    solve, fk, _, box = geometry
    x, y, yaw = point
    marks = np.asarray(CONFIG["tape_xy_mm"]) / 1000
    if (
        not np.isfinite(point).all()
        or np.any(point[:2] < marks.min(0) - 0.01)
        or np.any(point[:2] > marks.max(0) + 0.01)
    ):
        raise ValueError("Outside pick area")

    def ik(xy, z, rotation, first):
        for tilt in range(first, 24, 2):
            q, e = solve([*xy, z], rotation, START, tilt)
            if e <= 1e-5 and np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]):
                return q
        raise ValueError(f"IK unreachable {xy} at {z}")

    poses = dict(
        above_pick=ik((x, y), CARRY_Z, 90 + yaw, 7),
        pick=ik((x, y), Z + 0.0035 + raise_m, 90 + yaw, 0),
        above_bin=ik(box[:2], CARRY_Z, 90, 13),
        home=HOME.copy(),
    )
    for name in ("above_pick", "above_bin"):
        m = fk(poses[name])
        if not abs(m[2, 3] + .125 * m[2, 2] - CARRY_Z) <= 1e-5:
            raise ValueError("이송 높이 계산 오차 초과")
    return poses


def preflight(poses, limits):
    src = "home"
    seen = set()
    for dst, phase in STEPS:
        transit = phase == "return"
        placing = phase in ("carry1", "carry2")
        key = (frozenset((src, dst)), transit, placing)
        if key not in seen:
            try:
                validate(
                    [poses[src], poses[dst]],
                    limits,
                    transit=transit,
                    placing=placing,
                    opening=OPEN_MM,
                )
            except (RuntimeError, ValueError) as e:
                raise ValueError(f"{phase}: {e}") from e
            seen.add(key)
        src = dst


def checked_plan(point, geometry, limits):
    """Use cube symmetry only if the nominal descent fails the clearance check."""
    poses = plan(point, geometry, limits)
    try:
        preflight(poses, limits)
        return poses, 0, 0
    except ValueError as e:
        if not str(e).startswith(
            "descend: Insufficient modeled link or table clearance"
        ):
            raise
    turn = -90 if point[2] >= 0 else 90
    for dz, angle in ((0.002, turn), (0.004, 0), (0.004, turn)):
        try:
            poses = plan(point + [0, 0, angle], geometry, limits, raise_m=dz)
            preflight(poses, limits)
            return poses, angle, dz * 1000
        except ValueError:
            continue
    raise ValueError("All candidate grasps rejected")
