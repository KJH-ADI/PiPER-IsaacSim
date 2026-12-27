"""Deterministic, stratified, independent draws. All geometry values in SI units."""

import numpy as np
from records import ROOT, get

SPEC = get(ROOT / "configs/domain.json")
VERSION = SPEC["version"]
PALETTE = SPEC["palette"]
DIMS = ("side", "width", "depth", "rim")
COLS = (*DIMS, "dx", "dy", "yaw", "mass", "mu_s", "mu_d", "cube_color", "tray_color")
STREAMS = {
    "pilot": 1,
    "train": 2,
    "dev": 3,
    "probe": 4,
    "heldout": 5,
    "guard": 6,
    "vision": 7,
    "sweep": 8,
}
BASE = np.array([0.300, -0.130])
TARGET = np.array(SPEC["tray_xy_mm"]) * 0.001
THICK = SPEC["wall_mm"] * 0.001


def rgb(index):
    text = PALETTE[int(index)][1][1:]
    srgb = np.array(list(bytes.fromhex(text))) / 255.0
    return tuple(
        np.where(
            srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
        ).tolist()
    )


def rng(split, seed, turn):
    return np.random.default_rng(
        np.random.SeedSequence([491682, STREAMS[split], seed, turn])
    )


def sample(n, random, interval):
    low, high = interval
    return low + (high - low) * (random.permutation(n) + random.uniform(size=n)) / n


def shapes(n, split, seed, profile="standard"):
    random = rng(split, seed, 0)
    cfg = SPEC["profiles"][profile]
    return (
        np.stack([sample(n, random, cfg[k + "_mm"]) for k in DIMS], 1).astype("f4")
        * 0.001
    )


def cases(bank, split, seed, turn, profile="standard"):
    random = rng(split, seed, turn + 1)
    n = len(bank)
    cfg = SPEC["profiles"][profile]
    x, y, angle = [
        sample(n, random, SPEC["pose"][key]) for key in ("x_mm", "y_mm", "yaw_deg")
    ]
    mass, mu, ratio = [
        sample(n, random, cfg[k]) for k in ("mass_g", "mu_s", "mu_ratio")
    ]
    colors = [random.permutation(np.arange(n) % len(PALETTE)) for _ in range(2)]
    return np.column_stack(
        (
            bank,
            x * 0.001 - BASE[0],
            y * 0.001 - BASE[1],
            np.deg2rad(angle),
            mass * 0.001,
            mu,
            mu * ratio,
            *colors,
        )
    ).astype("f4")


def dataset(n, split, seed, turn, profile="standard"):
    return cases(shapes(n, split, seed, profile), split, seed, turn, profile)


def training_data(n, seed, step, profile="standard", variant="mixed"):
    # 3/4 lanes for learning. The remaining colliders never enter an update.
    m = 3 * n // 4
    learning = dataset(m, "train", seed, step, profile)
    if variant == "nominal":
        learning[:, :4] = [0.040, 0.160, 0.120, 0.078]
        learning[:, 7:10] = [0.025, 0.900, 0.801]
    return np.concatenate(
        (
            learning,
            dataset(n - m, "dev", 5203, 0, profile),
        )
    )


def evaluation_data(c, batch=0):
    n = c["envs"]
    split = c["split"]
    seed = c["seed"]
    if split == "sweep":
        # A two-by-two intervention on the very same pose, side and tray.
        rows = np.repeat(dataset(n // 4, split, seed, batch, c["profile"]), 4, axis=0)
        rows[:, 7:10] = np.tile(
            np.array([[m, mu, mu * 0.8] for m in [0.025, 0.16] for mu in [0.20, 1.15]]),
            (n // 4, 1),
        )
        return rows
    if split == "vision":
        # Preserve the two poses and all physics values exactly across each
        # pair. One pair of colors coincides, the other is always different.
        rows = np.repeat(dataset(n // 2, split, seed, batch, c["profile"]), 2, axis=0)
        rows[::2, 11] = rows[::2, 10]
        rows[1::2, 10] = (rows[::2, 10] + 3) % len(PALETTE)
        rows[1::2, 11] = (rows[::2, 10] + 6) % len(PALETTE)
        return rows
    return dataset(n, split, seed, batch, c["profile"])


def sensor_data(c, rows):
    if not c.get("camera_id"):
        return None
    from runner import folder_for
    from scripts.place_study import digest

    p = folder_for(c["camera_id"]) / "measurements.npz"
    if p.is_symlink() or digest(p) != c["camera_hash"]:
        raise RuntimeError("camera file changed")
    with np.load(p, allow_pickle=False) as f:
        if not np.array_equal(rows, f["cases"]):
            raise RuntimeError("sensor and physical scenes differ")
        observed = f["observations"]
    if (
        observed.dtype != np.float32
        or observed.shape != (len(rows), 7)
        or not np.isfinite(observed).all()
    ):
        raise RuntimeError("invalid depth estimate")
    if np.any(
        (observed[:, :4] < [0.025, 0.080, 0.075, 0.060])
        | (observed[:, :4] > [0.055, 0.195, 0.160, 0.11])
    ):
        raise RuntimeError("unreliable dimensions")
    return observed
