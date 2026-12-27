"""Versioned physical tray-task criteria. No policy, reward or simulator dependency."""

import torch

VERSION = "piper-place-v3"
PREVIOUS = "piper-place-v2"
ORIGINAL = "piper-place-v1"
HZ = 120
TICKS = 48
PHASES = (
    "align",
    "descend",
    "close",
    "lift_start",
    "lift_finish",
    "transfer_1",
    "transfer_2",
    "transfer_3",
    "lower",
    "release",
    "retract",
    "settle_1",
    "settle_2",
    "settle_3",
)
LENGTH = TICKS * len(PHASES)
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
)
TRAY_X, TRAY_Y = 0.30, 0.13
INNER_X, INNER_Y, WALL, RIM = 0.16, 0.12, 0.008, 0.078


def extents(xyzw):
    """Distance from cube center to the furthest corner along each world axis."""
    x, y, z, w = xyzw.unbind(-1)
    m = lambda a, b, c: 0.02 * (a.abs() + b.abs() + c.abs())
    return torch.stack(
        (
            m(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            m(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            m(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        ),
        -1,
    )


def judge(states, velocity, loads, version=VERSION):
    """states[T,N,15], twist[T,N,6], loads[T,N,5] (fingers, table, tray, arm)."""
    if version not in (VERSION, PREVIOUS, ORIGINAL):
        raise ValueError("wrong tray scoring version")
    n = states.shape[1]
    if (
        states.shape != (LENGTH + 1, n, 15)
        or loads.shape != (LENGTH + 1, n, 5)
        or velocity.shape != (LENGTH + 1, n, 6)
    ):
        raise ValueError("incomplete pick-place trace")
    p = states[:, :, 8:11]
    ext = extents(states[:, :, 11:15])
    bottom = p[..., 2] - ext[..., 2]
    gap = states[:, :, 6] - states[:, :, 7]
    finger = loads[:, :, :2]
    loaded = (finger.amin(2) > 0.02) & (gap > 0.029) & (gap < 0.054)
    center = p.new_tensor([TRAY_X, TRAY_Y])
    clearance = (
        p.new_tensor([INNER_X / 2, INNER_Y / 2])
        - (p[:, :, :2] - center).abs()
        - ext[:, :, :2]
    ).amin(2)
    grip, up, over, low, opened = 3 * TICKS, 5 * TICKS, 8 * TICKS, 9 * TICKS, 10 * TICKS
    grasp = loaded[grip - 7 : grip + 1].float().mean(0) >= 0.75
    high = p[up - 7 : up + 1, :, 2].amin(0) >= 0.090
    lift = grasp & high & loaded[up] & (loaded[up - 7 : up + 1].float().mean(0) >= 0.75)
    carried = loaded[up : low + 1].float().mean(0)
    loss = (~loaded[up : low + 1]).unfold(0, 7, 1).all(-1).any(0)
    drop = lift & (loss | ~loaded[low] | (p[up : over + 1, :, 2].amin(0) < 0.055))
    rim_margin = bottom[up : over + 1].amin(0) - RIM
    transport = lift & ~drop & (carried >= 0.95) & (rim_margin >= 0.002)
    aligned = clearance[low] >= 0.002
    if version != ORIGINAL:
        # Require arrival above the opening, not just a raised object anywhere.
        aligned = aligned & (clearance[over] >= 0)
        transport = transport & (clearance[over] >= 0)
    release_limit = 0.012 if version != ORIGINAL else 0.050
    lowered = (bottom[low] >= WALL - 0.002) & (bottom[low] <= WALL + release_limit)
    detached = (gap[opened] > 0.048) & (finger[opened].amax(1) < 0.02)
    inside = (
        (clearance >= 0)
        & ((bottom - WALL).abs() < 0.003)
        & (p[..., 2] + ext[..., 2] < RIM + 0.002)
    )
    speed = velocity[:, :, :3].norm(dim=-1)
    spin = velocity[:, :, 3:].norm(dim=-1)
    resting = (
        inside & (speed < 0.02) & (spin < 0.4) & (gap > 0.048) & (finger.amax(2) < 0.02)
    )
    stable = resting[-HZ:].all(0)
    peaks = loads[1:, :, 2:].amax(0)
    collision = peaks.amax(1) > 0.1
    code = torch.where(stable, 0, 9)
    # Earliest broken link in the causal chain, plus independent event flags below.
    for failed, label in [
        (~detached, 8),
        (~lowered, 7),
        (~aligned, 6),
        (~(lift & ~drop & (carried >= 0.95) & (rim_margin >= 0.002)), 5),
        (collision, 4),
        (drop, 3),
        (~lift, 2),
        (~grasp, 1),
    ]:
        code = torch.where(failed, label, code)
    return dict(
        success=code == 0,
        code=code,
        grasp=grasp,
        lift=lift,
        drop=drop,
        transport=transport,
        aligned=aligned,
        lowered=lowered,
        detached=detached,
        stable=stable,
        collision=collision,
        table_peak_n=peaks[:, 0],
        tray_peak_n=peaks[:, 1],
        arm_peak_n=peaks[:, 2],
        grip_force_n=finger[grip].amin(1),
        carried_fraction=carried,
        lift_height_mm=(p[up, :, 2] - 0.020) * 1000,
        rim_margin_mm=rim_margin * 1000,
        release_margin_mm=clearance[low] * 1000,
        release_bottom_mm=(bottom[low] - WALL) * 1000,
        landing_error_mm=(p[-1, :, :2] - center).norm(dim=1) * 1000,
        end_speed_mm_s=speed[-1] * 1000,
        end_spin_rad_s=spin[-1],
        rest_fraction=resting[-HZ:].float().mean(0),
        end_z_mm=p[-1, :, 2] * 1000,
    )
