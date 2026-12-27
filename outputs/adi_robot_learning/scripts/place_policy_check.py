"""Replay the six learned heads from saved states with NumPy on CPU.

No Isaac app, actuator or policy rollout. Check that the actions in the evidence
are in fact the selected network's outputs (including counterfactuals).
"""

import math
import argparse
import hashlib
import numpy as np
import torch

from records import get
from runner import folder_for

ANGLES = math.radians(40)
SCALE = np.array([0.04, 0.045, ANGLES])
LABELS = (
    "align_x",
    "align_y",
    "align_yaw",
    "grip",
    "height",
    "move_x",
    "move_y",
    "lower",
    "open",
)
SPLIT_ID = {"train": 1, "development": 2, "probe": 3, "test": 4}


def generate(count, split, seed=0, iteration=0, variation="xy_yaw"):
    """Independent replication of the frozen reset protocol."""
    if split == "development":
        seed = iteration = 0
    s = np.random.SeedSequence([20261226, SPLIT_ID[split], seed, iteration])
    samples = (np.random.default_rng(s).uniform(-1, 1, (count, 3)) * SCALE).astype("f4")
    if split == "train":
        samples[:, :2] *= int(variation in ("xy", "xy_yaw"))
        samples[:, 2] *= int(variation in ("yaw", "xy_yaw"))
    return samples


def require(value, message):
    if not value:
        raise ValueError(message)


def checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["evaluation"] == "piper-place-v3", "Requires the fixed v3 protocol")
    return state


def weights(state):
    return {
        k: v.detach().double().numpy()
        for k, v in state.items()
        if k.startswith("actor.")
    }


def head(w, j, x):
    prefix = f"actor.{j}."

    def layer(k, u):
        return np.tanh(u @ w[prefix + k + ".weight"].T + w[prefix + k + ".bias"])

    return layer("2", layer("0", x))


def reconstruct(t, w, method):
    # Each vector is derived from measured states at the start of the decision.
    x, y, z, wq = t[0, :, 11:15].T
    yaw = np.arctan2(2 * (x * y + wq * z), 1 - 2 * (y * y + z * z))
    p = np.column_stack([t[0, :, 8] - 0.30, t[0, :, 9] + 0.13, yaw]) / SCALE
    if method in ("constant", "geometry"):
        commands = np.tile(
            [0.0, 0, 0, 0.68, 0.84, 0, 0.115 / 0.175, 0.90, 0.77], (len(p), 1)
        )
        if method == "geometry":
            commands[:, :3] = p * np.array([0.040 / 0.055, 0.045 / 0.06, 40 / 48])
        return commands
    if method in ("mask_xy", "mask_pose"):
        p[:, :2] = 0
    if method in ("mask_yaw", "mask_pose"):
        p[:, 2] = 0

    def gap(i):
        return (t[i, :, 6] - t[i, :, 7]) / 0.07

    def state(i):
        return np.column_stack([(t[i, :, 10] - 0.020) / 0.120, gap(i)])

    reach = head(w, 0, p)
    grasp = head(w, 1, state(96))
    close_cmd = (0.043 - 0.025 * grasp[:, 0]) / 0.07
    lift = head(w, 2, np.column_stack([gap(144), close_cmd]))
    move = head(w, 3, state(240))
    lower = head(w, 4, np.column_stack([state(384), (t[384, :, 9] - 0.13) / 0.26]))
    release = head(w, 5, state(432))
    if method == "zero_transfer":
        move[:] = 0
    if method == "zero_release":
        release[:] = 0
    return np.concatenate([reach, grasp, lift, move, lower, release], axis=1)


def measured_xyyaw(t, asset):
    """Independently project measured revolute joints to the tip at approach and descent."""
    from pxr import Usd
    from simulation.sim_ik import IK

    require(not asset.is_symlink() and asset.is_file(), "Missing local arm description")
    stage = Usd.Stage.Open(str(asset))
    ik = IK(stage)
    q = t[[48, 96, 240, 384, 432], :, :6]
    poses = np.asarray([ik.fk(a) for a in q.reshape(-1, 6)], dtype=np.float64).reshape(
        *q.shape[:2], 4, 4
    )
    tip = poses[..., :3, 3] + poses[..., :3, 2] * 0.13503
    yaw = np.arctan2(-poses[..., 0, 0], poses[..., 1, 0])
    return tip, yaw


def policy_tracking(t, actions, spawn, asset):
    target = spawn.astype("f8")
    target[:, :2] += [0.30, -0.13]
    command = actions[:, :3].astype("f8") * [0.055, 0.06, np.deg2rad(48)] + [
        0.30,
        -0.13,
        0,
    ]
    tip, yaw = measured_xyyaw(t, asset)
    real = np.column_stack([tip[1, :, :2], yaw[1]])

    def mae(a, b):
        err = np.abs(a - b) * [1000, 1000, 180 / np.pi]
        return err.mean(axis=0).tolist()

    per_stage = [
        np.column_stack([command[:, :2], np.full(len(actions), z)])
        for z in (0.065, 0.016)
    ]
    lift_height = 0.101 + 0.055 * actions[:, 4]
    low = 0.047 - 0.019 * actions[:, 7]
    dest = np.column_stack([0.30 + 0.06 * actions[:, 5], 0.015 + 0.175 * actions[:, 6]])
    per_stage.extend(
        [
            np.column_stack([command[:, :2], lift_height]),
            np.column_stack([dest, lift_height]),
            np.column_stack([dest, low]),
        ]
    )
    track = np.linalg.norm(tip - np.stack(per_stage), axis=2) * 1000
    return dict(
        command_mae=mae(command, target),
        measured_mae=mae(real, target),
        tracking_mae=mae(real, command),
        tracking_p95_mm=np.quantile(track, 0.95, axis=1).tolist(),
        tracking_max_mm=np.max(track, axis=1).tolist(),
        command_open_mm=float(np.mean(38 + 21 * actions[:, 8])),
        measured_gap_mm=float(np.mean(1000 * (t[480, :, 6] - t[480, :, 7]))),
        measured_tip_lower_mm=float(tip[4, :, 2].mean() * 1000),
    )


def policy_check(key, include_fk=True):
    folder = folder_for(key)
    result = get(folder / "result.json")
    cfg = get(folder / "config.json")
    require(result.get("evaluation") == "piper-place-v3", "Not a v3 placement")
    source = (
        folder if result["split"] == "development" else folder_for(result["source"])
    )
    path = source / "best.pt"
    model = checkpoint(path)
    require(model["step"] == result["checkpoint_iteration"], "step mismatch")
    require(model["randomization"] == result["randomization"], "randomization mismatch")
    require(model["seed"] == result.get("model_seed", result["seed"]), "seed mismatch")
    if result["split"] != "development":
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == result["policy_sha256"],
            "model changed",
        )
    require(model["params"] == result["params"], "parameters mismatch")
    w = weights(model["agent"])
    expected = generate(result["episodes"], result["split"], cfg["seed"])
    errors = {}
    score = {}
    for method in result.get("recorded_methods", ["policy"]):
        require(
            method
            in (
                "policy",
                "initial",
                "mask_xy",
                "mask_yaw",
                "mask_pose",
                "zero_transfer",
                "zero_release",
                "constant",
                "geometry",
            ),
            "unknown method",
        )
        proposed = w
        if method == "initial":
            # Rebuild only the initial random weights. All forward calls are independent.
            from training.waypoint_ppo import PlaceAgent

            torch.manual_seed(model["seed"])
            proposed = weights(PlaceAgent().state_dict())
        binary = "replay.npz" if method == "policy" else f"trace_{method}.npz"
        with np.load(folder / binary, allow_pickle=False) as recorded:
            t = recorded["states"].astype("f8")
            action = recorded["actions"]
            require(
                np.array_equal(recorded["spawns"], expected),
                f"{key} {method} seed reconstruction",
            )
        predicted = reconstruct(t, proposed, method)
        err = float(np.max(np.abs(predicted - action)))
        require(
            err < 2e-5,
            f"{key} {method}, wrong action {err}: {np.abs(predicted - action).max(0)}",
        )
        errors[method] = err
        if method == "policy" and include_fk:
            score = policy_tracking(t, action, expected, folder / "arm.usda")
    return dict(max_abs_action_error=errors, **score)


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--skip-fk", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for key in args.ids:
        print(key, json.dumps(policy_check(key, not args.skip_fk)))
