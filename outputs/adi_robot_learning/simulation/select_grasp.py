"""Choose a feasible fixed wrist orientation before starting a simulated episode."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from .gripper_geometry import GripperGeometry


def _search(ik, stage, scenario, heights, tilts):
    px, py = scenario["block_xy"]
    bx, by = scenario["box_xy"]
    yaw = scenario.get("yaw_deg", 0)
    geom = GripperGeometry(stage, ik)
    candidates = []
    for height in heights:
        for tilt in tilts:
            rotation = (
                R.from_euler("z", yaw, degrees=True).as_matrix()
                @ R.from_euler("y", tilt, degrees=True).as_matrix()
                @ R.from_euler("z", 90, degrees=True).as_matrix()
                @ np.diag([1.0, -1.0, -1.0])
            )
            q = np.deg2rad([0, 90, -50, 0, 50, 0])
            margin = 1e9
            minimum = 1e9
            targets = [
                [px, py, height],
                [px, py, 0.016],
                [px, py, height],
                [bx, by, height],
                [bx, by, 0.12],
                [bx, by, height],
            ]
            try:
                first = ik.solve(targets[0], q, rotation)
                q = first.copy()
                for a, b in zip(targets, targets[1:]):
                    for u in np.linspace(0, 1, 12):
                        q = ik.solve(
                            np.array(a) * (1 - u) + np.array(b) * u, q, rotation
                        )
                        margin = min(
                            margin,
                            float(np.min(np.r_[q - ik.bounds[0], ik.bounds[1] - q])),
                        )
                # Full-width descent is the worst table clearance for this fixed orientation.
                low = ik.solve([px, py, 0.016], first, rotation)
                minimum = float(
                    geom.vertices(low, [scenario["width"] / 2, -scenario["width"] / 2])[
                        :, 2
                    ].min()
                )
                if minimum < 0.005:
                    continue
                candidates.append((margin, height, tilt, rotation, first, minimum))
                if margin > np.deg2rad(3):
                    return (
                        rotation,
                        first,
                        height,
                        {
                            "tilt_deg": tilt,
                            "height_m": height,
                            "sampled_joint_limit_margin_deg": float(np.rad2deg(margin)),
                            "predicted_finger_table_clearance_m": minimum,
                            "selection": "first path with >3deg margin; sampled kinematic check only",
                        },
                    )
            except ValueError:
                continue
    if not candidates:
        raise ValueError("preflight_no_feasible_grasp_path")
    margin, height, tilt, rotation, first, minimum = max(candidates, key=lambda v: v[0])
    if margin < np.deg2rad(1):
        raise ValueError("preflight_insufficient_joint_margin")
    return (
        rotation,
        first,
        height,
        {
            "tilt_deg": tilt,
            "height_m": height,
            "sampled_joint_limit_margin_deg": float(np.rad2deg(margin)),
            "predicted_finger_table_clearance_m": minimum,
            "selection": "best sampled feasible path",
        },
    )


def select(ik, stage, scenario):
    # Prefer the already validated path family. Only expand if it is infeasible.
    errors = []
    for offset in [0, 90, -90, 180]:
        modified = dict(scenario)
        modified["yaw_deg"] = scenario.get("yaw_deg", 0) + offset
        for heights, tilts in [
            ([0.15, 0.17, 0.14], [-20, -25, -30, -35]),
            ([0.13, 0.125, 0.12, 0.115, 0.11], [-15, -20, -25, -30, -35]),
        ]:
            try:
                rot, q, height, info = _search(ik, stage, modified, heights, tilts)
                info["grasp_yaw_offset_deg"] = offset
                info["grasp_width_axis"] = 0 if abs(offset) == 90 else 1
                info["expanded_search"] = offset != 0 or height < 0.14
                return rot, q, height, info
            except ValueError as e:
                errors.append(str(e))
    raise ValueError("preflight_no_feasible_grasp_path_in_expanded_search")
