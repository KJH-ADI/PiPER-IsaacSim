"""v4 geometry-aware criteria and the causal, online grasp interlock (torch)."""

import math
import torch
from evaluation.placement import TICKS, LENGTH, HZ, extents
from .cases import TARGET, THICK

CLOSE, UP, OVER, LOW, OPEN = (TICKS * k for k in (3, 5, 8, 9, 10))
ABORT = ("none", "no_grasp", "lost_lift", "low_lift", "lost_transfer", "lost_lower")
CODES = (
    "success",
    "miss_grasp",
    "no_lift",
    "premature_drop",
    "collision",
    "low_transfer",
    "off_target",
    "release_height",
    "not_open",
    "unstable",
    "interlock",
)
EVENTS = (
    "grasp",
    "lift",
    "transport",
    "aligned",
    "lowered",
    "detached",
    "stable",
    "drop",
    "collision",
    "aborted",
    "preblocked",
    "transfer_started",
    "empty_start",
    "success",
)
N_WINDOW = 8
N_MIN = 6
N_LOSS = 5


def half_span(q, side):
    # Rotate every half-edge, sum its absolute projections on the world axes.
    return extents(q) * (side / 0.04)[..., None]


def bilateral(frame, load, side):
    span = frame[..., 6] - frame[..., 7]
    return (
        (load[..., :2].amin(-1) > 0.02)
        & (span > side - 0.003)
        & (span < side * math.sqrt(2) + 0.003)
    )


def proven(g):
    return (g.sum(0) >= N_MIN) & g[-1]


def gate(k, states, loads, shape):
    """Exclusively read past and present observations. No scoring or lookahead."""
    if not CLOSE <= k <= LOW:
        raise ValueError("outside the grip interval")
    side = shape[:, 0]
    a = k - N_WINDOW + 1
    grip = bilateral(states[a : k + 1], loads[a : k + 1], side)
    if k == CLOSE:
        return (~proven(grip)).long()
    if k == UP:
        p = states[a : k + 1]
        bottom = p[..., 10] - half_span(p[..., 11:15], side)[..., 2]
        enough = ((bottom.amin(0) - shape[:, 3]) >= 0.002) & (
            p[..., 10].amin(0) >= 0.090
        )
        return torch.where(~proven(grip), 2, (~enough).long() * 3)
    lost = ~grip[-N_LOSS:].any(0)
    if k == LOW:
        lost = lost | ~grip[-1]
    return lost.long() * (2 if k < UP else 4 if k <= OVER else 5)


def judge(states, velocity, loads, shape, abort, tick, started):
    n = len(shape)
    if (
        states.shape != (LENGTH + 1, n, 15)
        or loads.shape != (LENGTH + 1, n, 5)
        or velocity.shape != (LENGTH + 1, n, 6)
        or shape.shape != (n, 4)
    ):
        raise ValueError("incomplete variable-cube rollout")
    side = shape[:, 0]
    rim = shape[:, 3]
    p = states[..., 8:11]
    ext = half_span(states[..., 11:15], side)
    bottom = p[..., 2] - ext[..., 2]
    opening = states[..., 6] - states[..., 7]
    finger = loads[..., :2]
    loaded = bilateral(states, loads, side)
    target = p.new_tensor(TARGET)
    clearance = (shape[:, 1:3] / 2 - (p[..., :2] - target).abs() - ext[..., :2]).amin(2)
    grasp = proven(loaded[CLOSE - N_WINDOW + 1 : CLOSE + 1])
    lift = (
        grasp
        & proven(loaded[UP - N_WINDOW + 1 : UP + 1])
        & (p[UP - N_WINDOW + 1 : UP + 1, :, 2].amin(0) >= 0.090)
    )
    support = loaded[UP : LOW + 1]
    carried = support.float().mean(0)
    loss = (~support).unfold(0, N_LOSS, 1).all(-1).any(0)
    # Loss before the lift gate is also a drop if the object had already cleared 20 mm.
    fell_lifting = (bottom[CLOSE : UP + 1].amax(0) > 0.020) & ~loaded[UP]
    drop = (grasp & fell_lifting) | (
        lift & (loss | ~loaded[LOW] | (p[UP : OVER + 1, :, 2].amin(0) < 0.055))
    )
    margin = bottom[UP : OVER + 1].amin(0) - rim
    preblocked = (tick >= 0) & (tick <= UP)
    sustained = lift & ~drop & (carried >= 0.95) & (margin >= 0.002) & started
    transport = sustained & (clearance[OVER] >= 0)
    aligned = (clearance[LOW] >= 0.002) & (clearance[OVER] >= 0)
    lowered = (bottom[LOW] >= THICK - 0.002) & (bottom[LOW] <= THICK + 0.012)
    free = (opening > side + 0.004) & (finger.amax(2) < 0.02)
    inside = (
        (clearance >= 0)
        & ((bottom - THICK).abs() < 0.003)
        & (p[..., 2] + ext[..., 2] < rim + 0.002)
    )
    speed = velocity[..., :3].norm(dim=2)
    spin = velocity[..., 3:].norm(dim=2)
    rest = inside & (speed < 0.02) & (spin < 0.4) & free
    stable = rest[-HZ:].all(0)
    peaks = loads[1:, :, 2:].amax(0)
    collision = peaks.amax(1) > 0.1
    code = torch.where(stable, 0, 9)
    for failed, idx in [
        (abort != 0, 10),
        (~free[OPEN], 8),
        (~lowered, 7),
        (~aligned, 6),
        (~sustained, 5),
        (collision, 4),
        (drop, 3),
        (~lift, 2),
        (~grasp, 1),
    ]:
        code = torch.where(failed, idx, code)
    return dict(
        success=code == 0,
        code=code,
        grasp=grasp,
        lift=lift,
        transport=transport,
        aligned=aligned,
        lowered=lowered,
        detached=free[OPEN],
        stable=stable,
        drop=drop,
        collision=collision,
        aborted=abort != 0,
        preblocked=preblocked,
        transfer_started=started,
        empty_start=started & ~loaded[UP],
        abort=abort,
        abort_tick=tick,
        table_peak_n=peaks[:, 0],
        tray_peak_n=peaks[:, 1],
        arm_peak_n=peaks[:, 2],
        grip_force_n=finger[CLOSE].amin(1),
        carried_fraction=carried,
        lift_height_mm=(p[UP, :, 2] - side / 2) * 1000,
        rim_margin_mm=margin * 1000,
        release_margin_mm=clearance[LOW] * 1000,
        release_bottom_mm=(bottom[LOW] - THICK) * 1000,
        landing_error_mm=(p[-1, :, :2] - target).norm(dim=1) * 1000,
        end_speed_mm_s=speed[-1] * 1000,
        end_spin_rad_s=spin[-1],
        rest_fraction=rest[-HZ:].float().mean(0),
        end_z_mm=p[-1, :, 2] * 1000,
    )
