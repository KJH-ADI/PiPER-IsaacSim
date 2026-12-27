"""Independent NumPy tray replay audit. No actor, trainer or scoring function import."""

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from records import RUNS, get


def recalculate(states, velocity, loads, version="piper-place-v3", *, grip_max=0.054):
    t = states.astype(np.float64)
    p = t[:, :, 8:11]
    gap = t[:, :, 6] - t[:, :, 7]
    contacts = loads[:, :, :2]
    contact = (contacts > 0.02).all(2) & (gap > 0.029) & (gap < grip_max)
    rot = (
        Rotation.from_quat(t[:, :, 11:].reshape(-1, 4))
        .as_matrix()
        .reshape((*p.shape, 3))
    )
    # Explicit eight corners (different from the torch half-extent calculation).
    directions = np.array(
        [[x, y, z] for x in (-0.02, 0.02) for y in (-0.02, 0.02) for z in (-0.02, 0.02)]
    )
    points = p[:, :, None, :] + np.einsum("tnij,kj->tnki", rot, directions)
    clearance = np.minimum(
        0.080 - abs(points[:, :, :, 0] - 0.3), 0.06 - abs(points[:, :, :, 1] - 0.13)
    ).min(2)
    bottom = points[:, :, :, 2].min(2)
    grasp = contact[137:145].sum(0) >= 6
    lift = (
        grasp
        & (p[233:241, :, 2].min(0) >= 0.09)
        & contact[240]
        & (contact[233:241].sum(0) >= 6)
    )
    passing = contact[240:433]
    lost = np.lib.stride_tricks.sliding_window_view(~passing, 7, axis=0).all(-1).any(0)
    drop = lift & (lost | ~contact[432] | (p[240:385, :, 2].min(0) < 0.055))
    transfer = (
        lift & ~drop & (passing.mean(0) >= 0.95) & (bottom[240:385].min(0) >= 0.080)
    )
    aligned = clearance[432] >= 0.002
    carried = transfer
    if version != "piper-place-v1":
        aligned = aligned & (clearance[384] >= 0)
        transfer = transfer & (clearance[384] >= 0)
    lowered = (bottom[432] >= 0.006) & (
        bottom[432] <= (0.020 if version != "piper-place-v1" else 0.058)
    )
    detached = (gap[480] > 0.048) & (contacts[480].max(1) < 0.02)
    stable = (
        (clearance >= 0)
        & (abs(bottom - 0.008) < 0.003)
        & (points[:, :, :, 2].max(2) < 0.080)
    )
    stable &= (np.linalg.norm(velocity[:, :, :3], axis=2) < 0.02) & (
        np.linalg.norm(velocity[:, :, 3:], axis=2) < 0.4
    )
    stable &= (gap > 0.048) & (contacts.max(2) < 0.02)
    stable = stable[-120:].all(0)
    collision = loads[1:, :, 2:].max((0, 2)) > 0.10
    code = np.select(
        [
            ~grasp,
            ~lift,
            drop,
            collision,
            ~carried,
            ~aligned,
            ~lowered,
            ~detached,
            ~stable,
        ],
        list(range(1, 10)),
        default=0,
    )
    return dict(
        success=code == 0,
        code=code,
        grasp=grasp,
        lift=lift,
        transport=transfer,
        aligned=aligned,
        lowered=lowered,
        detached=detached,
        stable=stable,
        drop=drop,
        collision=collision,
    )


KEYS = (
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


def verify_trace(file, episodes, version, method):
    n = len(episodes)
    with np.load(file, allow_pickle=False) as z:
        states = z["states"]
        vel, forces = z["velocity"], z["force_n"]
        spawns, actions = z["spawns"], z["actions"]
        assert (
            z["hz"] == 120 and states.shape == (673, n, 15) and actions.shape == (n, 9)
        )
        assert vel.shape == (673, n, 6) and forces.shape == (673, n, 5)
        assert (
            np.isfinite(states).all()
            and np.isfinite(vel).all()
            and np.isfinite(forces).all()
        )
        assert np.allclose(
            states[0, :, 8:10] - [0.30, -0.13], spawns[:, :2], atol=0.0001
        )
        assert np.allclose(
            2 * np.arctan2(states[0, :, 13], states[0, :, 14]),
            spawns[:, 2],
            atol=0.0001,
        )
        assert np.allclose(np.linalg.norm(states[:, :, 11:], axis=2), 1, atol=1e-4)
        assert (np.abs(actions) <= 1).all() and np.all(forces >= 0)
        assert [r["index"] for r in episodes] == list(range(n))
        assert np.array_equal(
            actions, [[r["actions"][k] for k in KEYS] for r in episodes]
        )
        if method == "zero_transfer":
            assert np.all(actions[:, 5:7] == 0)
        if method == "zero_release":
            assert np.all(actions[:, 8] == 0)
        if method in ("mask_pose", "constant"):
            assert np.allclose(actions[:, :3], actions[0, :3], atol=1e-6)
        if method == "geometry":
            assert np.allclose(
                actions[:, :3] * [0.055, 0.060, np.deg2rad(48)], spawns, atol=1e-4
            )
        if method == "constant":
            assert np.allclose(actions[:, :3], 0)
    for i in range(0, n, 64):
        ix = slice(i, i + 64)
        flags = recalculate(states[:, ix], vel[:, ix], forces[:, ix], version)
        for label, v in flags.items():
            expected = [r[label] for r in episodes[ix]]
            assert np.array_equal(v, expected), (
                file.name,
                label,
                i,
                np.where(v != expected)[0],
            )
    return spawns, states


def audit(folder, result, episodes):
    n = len(episodes)
    assert result["episodes"] == n and result["evaluation"] in (
        "piper-place-v1",
        "piper-place-v2",
        "piper-place-v3",
    )
    spawns, states = verify_trace(
        folder / "replay.npz", episodes, result["evaluation"], "policy"
    )
    for label, count in result["counts"].items():
        assert sum(int(r[label]) for r in episodes) == count
        assert np.isclose(count / n, result[label + "_rate"])
    assert result["successes"] == result["counts"]["success"]
    assert sum(result["failures"].values()) + result["successes"] == n
    if result["split"] == "development":
        print(folder.name, "OK development", result["successes"], "/", n)
        return
    assert hashlib.sha256(spawns.tobytes()).hexdigest() == result["poses_sha256"]
    assert (
        hashlib.sha256((RUNS / result["source"] / "best.pt").read_bytes()).hexdigest()
        == result["policy_sha256"]
    )
    paired = get(folder / "paired_trials.json")
    if result["split"] == "test" and result["evaluation"] == "piper-place-v3":
        assert set(result["recorded_methods"]) == set(paired["arms"])
    assert np.array_equal(spawns, paired["spawns"])
    for label, summary in {"policy": result, **result["diagnostics"]}.items():
        cases = episodes if label == "policy" else get(folder / (label + ".json"))
        assert len(cases) == n == summary["episodes"]
        if label != "policy" and label in result.get("recorded_methods", []):
            assert label in {
                "initial",
                "constant",
                "geometry",
                "mask_xy",
                "mask_yaw",
                "mask_pose",
                "zero_release",
                "zero_transfer",
            }
            other = verify_trace(
                folder / f"trace_{label}.npz", cases, result["evaluation"], label
            )[0]
            assert np.array_equal(spawns, other)
        assert np.allclose(
            [[v["x_m"], v["y_m"]] for v in cases],
            spawns[:, :2] + [0.30, -0.13],
            atol=0.0001,
        )
        assert np.allclose(
            [v["yaw_deg"] for v in cases], np.rad2deg(spawns[:, 2]), atol=0.0001
        )
        for field, col in paired["arms"][label].items():
            assert col == [v[field] for v in cases]
            if field != "code":
                assert sum(col) == summary["counts"][field]
        assert paired["arms"][label]["code"].count(0) == summary["successes"]
    frames = get(folder / "frames.json")
    render = get(folder / "render.json")
    index = render["env_index"]
    assert (
        len(frames) == 85
        and render["success"]
        and (folder / "episode.mp4").stat().st_size > 10000
    )
    for j, frame in enumerate(frames):
        a = states[8 * j, index]
        assert frame["sample"] == 8 * j and np.allclose(frame["joints_rad"], a[:6])
        assert np.allclose(frame["cube_position_m"], a[8:11]) and np.allclose(
            frame["cube_xyzw"], a[11:]
        )
        assert (folder / frame["filename"]).stat().st_size > 1000
    print(
        folder.name,
        "OK tray",
        result["successes"],
        "/",
        n,
        "matched arms",
        len(paired["arms"]),
        "frames",
        len(frames),
    )
