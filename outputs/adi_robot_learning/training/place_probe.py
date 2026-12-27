"""Physical positive and negative controls on the placement task. No PPO updates."""

import torch
import numpy as np
from evaluation.placement import TICKS, PHASES, judge
from records import put


def execute(env, c, folder):
    n = env.num_envs
    device = env.device
    rng = np.random.default_rng(c["seed"])
    poses = rng.uniform(-1, 1, (n, 3)) * np.array([0.040, 0.045, np.deg2rad(40)])
    poses[:4] = [
        [0, 0, 0],
        [-0.04, -0.045, -0.698],
        [0.04, 0.045, 0.698],
        [0.04, -0.045, 0.698],
    ]
    env.spawns = torch.tensor(poses, device=device, dtype=torch.float32)
    out = {}
    if n == 128 and env.version == "piper-place-v2":
        out["sweep_grid"] = clearance_sweep(env, folder)
        env.spawns = torch.tensor(poses, device=device, dtype=torch.float32)

    for idx, method in enumerate(
        [
            "aligned",
            "finger_wall",
            "blocked",
            "closed",
            "no_grasp",
            "short",
            "constant",
            "low",
            "sweep",
            "high_release",
        ]
    ):
        if (folder / "STOP").exists():
            break
        obs = env.reset()[0]["policy"]
        print("RESET", obs[:4, :6], flush=True)
        assert (
            (
                obs[:, :3] * obs.new_tensor([0.04, 0.045, np.deg2rad(40)]) - env.spawns
            ).abs()
            < 0.0001
        ).all()
        a = env.spawns.clone()
        for i in range(len(PHASES)):
            a.zero_()
            if i == 0 and method != "constant":
                a[:] = env.spawns / env.spawns.new_tensor(
                    [0.055, 0.060, np.deg2rad(48)]
                )
            elif i == 2:
                a[:, 0] = -0.95 if method == "no_grasp" else 0.68
            elif i == 3:
                a[:, 0] = -0.7 if method == "low" else 0.84
            elif i == 5:
                a[:, 1] = (
                    (0.067 - 0.015) / 0.175
                    if method == "blocked"
                    else (0.13 - 0.015) / 0.175
                )
            elif i == 8:
                a[:, 0] = 0.90 if env.version != "piper-place-v1" else 0.55
            elif i == 9:
                a[:, 0] = -0.6 if method == "closed" else 0.77
            if method == "finger_wall" and i == 5:
                a[:, 1] = (0.095 - 0.015) / 0.175
            if method == "short" and i == 5:
                a[:, 1] = -0.25
            if method == "sweep" and i == 8:
                a[:, 0] = torch.linspace(1.0, 0.0, n, device=device)
            if method == "high_release" and i == 8:
                a[:, 0] = -0.94
            env.step(a)
        s = judge(env.trace, env.velocity, env.loads, env.version)
        out[method] = {k: float(v.float().mean()) for k, v in s.items()}
        print(method, out[method], flush=True)
        print("CODES", s["code"].cpu().tolist(), flush=True)
        print("LOADS", env.loads[1:].amax((0, 1)), flush=True)
        np.savez_compressed(
            folder / (method + ".npz"),
            states=env.trace.cpu().numpy(),
            velocity=env.velocity.cpu().numpy(),
            loads=env.loads.cpu().numpy(),
            spawns=poses,
            hz=120,
            ticks=TICKS,
        )
        put(folder / "probe.json", out)
    return out


def clearance_sweep(env, folder):
    """Fixed test fixture; independent of any training run. 8×8×2 per vertical level."""
    import csv
    from itertools import product
    from evaluation.placement import CODES

    settings = list(
        product(
            [-5, 5], [-10, -6, -3, -1, 0, 1, 3, 6], [50, 54, 58, 62, 66, 68, 70, 74]
        )
    )
    x, y, w = torch.tensor(settings, dtype=torch.float32, device=env.device).T
    env.spawns = torch.zeros((128, 3), device=env.device)
    out = []
    with (folder / "clearance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "target_x_offset_mm",
                "target_y_offset_mm",
                "width_mm",
                "tip_z_mm",
                "outcome",
                "hit",
                "tray_peak_n",
                "arm_peak_n",
                "first_hit_tick",
                "peak_tick",
                "bottom_mm",
            ]
        )
        for z in (25, 28, 31, 35):
            if (folder / "STOP").exists():
                break
            env.reset()
            for i in range(len(PHASES)):
                a = torch.zeros_like(env.spawns)
                if i == 2:
                    a[:, 0] = 0.68
                if i == 3:
                    a[:, 0] = 0.84
                if i == 5:
                    a[:, 0] = x / 60
                    a[:, 1] = (115 + y) / 175
                if i == 8:
                    a[:, 0] = (45 - z) / 21
                if i == 9:
                    a[:, 0] = (w - 45) / 31
                env.step(a)
            peaks = env.loads[1:, :, 2:].amax(2).cpu().numpy()
            s = {k: v.cpu().numpy() for k, v in env.stats.items()}
            for j, (dx, dy, width) in enumerate(settings):
                hit = np.where(peaks[:, j] > 0.1)[0]
                writer.writerow(
                    [
                        dx,
                        dy,
                        width,
                        z,
                        CODES[s["code"][j]],
                        int(s["collision"][j]),
                        s["tray_peak_n"][j],
                        s["arm_peak_n"][j],
                        int(hit[0] + 1) if len(hit) else -1,
                        int(peaks[:, j].argmax() + 1),
                        s["release_bottom_mm"][j],
                    ]
                )
            file.flush()
            out.append(
                dict(
                    z=z,
                    collision=int(s["collision"].sum()),
                    success=int(s["success"].sum()),
                )
            )
    return out
