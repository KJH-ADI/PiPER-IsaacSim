"""Independent CPU reconstruction of v4 scores, interlocks and physical evidence.
No Kit, simulated control loop, training functions or online judging code is used.
"""

from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from records import get
from runner import folder_for
from scripts.place_study import digest

NAMES = (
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
FAIL = (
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
REASONS = ("none", "no_grasp", "lost_lift", "low_lift", "lost_transfer", "lost_lower")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def spans(t, d):
    q = t[..., 11:15].astype("f8")
    require(np.max(abs(np.linalg.norm(q, axis=-1) - 1)) < 0.0001, "bad quaternions")
    r = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)
    # Maximum over the four opposite corner pairs, recomputed from quaternions.
    return (
        np.max(
            abs(r @ np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]).T),
            axis=-1,
        )
        * (d / 2)[None, :, None]
    )


def first_stop(t, f, side, h, enabled):
    n = len(side)
    when = np.full(n, -1)
    why = np.zeros(n, dtype=int)
    if not enabled:
        return when, why
    good = (
        (np.min(f[:, :, :2], 2) > 0.02)
        & (t[:, :, 6] - t[:, :, 7] > side - 0.003)
        & (t[:, :, 6] - t[:, :, 7] < np.sqrt(2) * side + 0.003)
    )
    heights = t[233:241, :, 10] - spans(t[233:241], side)[..., 2]
    for j in range(n):
        if good[137:145, j].sum() < 6 or not good[144, j]:
            when[j], why[j] = 144, 1
            continue
        consecutive = 0
        for k in range(145, 433):
            consecutive = 0 if good[k, j] else consecutive + 1
            if k == 240:
                if good[233:241, j].sum() < 6 or not good[k, j]:
                    when[j], why[j] = k, 2
                    break
                if heights[:, j].min() - h[j] < 0.002 or t[233:241, j, 10].min() < 0.09:
                    when[j], why[j] = k, 3
                    break
            if consecutive >= 5 or (k == 432 and not good[k, j]):
                when[j], why[j] = k, (2 if k < 240 else (4 if k <= 384 else 5))
                break
    return when, why


def recalculate(t, v, f, rows, sensed, enabled):
    side, w, d, h = rows[:, :4].T
    p = t[..., 8:11]
    outer = spans(t, side)
    floor = p[..., 2] - outer[..., 2]
    margin = np.min(
        np.array([w / 2, d / 2]).T - abs(p[..., :2] - [0.3, 0.13]) - outer[..., :2],
        axis=2,
    )
    gap = t[..., 6] - t[..., 7]
    grip = (
        (np.min(f[..., :2], 2) > 0.02)
        & (gap > side - 0.003)
        & (gap < side * 2**0.5 + 0.003)
    )
    free = (np.max(f[..., :2], 2) < 0.02) & (gap > side + 0.004)
    grasp = grip[144] & (grip[137:145].sum(0) >= 6)
    lift = (
        grasp
        & grip[240]
        & (grip[233:241].sum(0) >= 6)
        & (p[233:241, :, 2].min(0) >= 0.09)
    )
    support = grip[240:433]
    carried = support.mean(0)
    five = np.logical_or.reduce([support[j : j + len(support) - 4] for j in range(5)])
    drop = (grasp & (floor[144:241].max(0) > 0.020) & ~grip[240]) | (
        lift & (~five.all(0) | ~grip[432] | (p[240:385, :, 2].min(0) < 0.055))
    )
    ticks, reasons = first_stop(t, f, sensed[:, 0], sensed[:, 3], enabled)
    pre = (ticks != -1) & (ticks <= 240)
    clear = floor[240:385].min(0) - h
    moved = lift & ~drop & (carried >= 0.95) & (clear >= 0.002) & ~pre
    aligned = (margin[432] >= 0.002) & (margin[384] >= 0)
    low = (floor[432] >= 0.006) & (floor[432] <= 0.020)
    inside = (
        (margin >= 0)
        & (abs(floor - 0.008) < 0.003)
        & (p[..., 2] + outer[..., 2] < h + 0.002)
    )
    stable = (
        inside
        & free
        & (np.linalg.norm(v[..., :3], axis=-1) < 0.02)
        & (np.linalg.norm(v[..., 3:], axis=-1) < 0.4)
    )[-120:].all(0)
    collision = (f[1:, :, 2:] > 0.1).any(axis=(0, 2))
    code = np.select(
        [
            ~grasp,
            ~lift,
            drop,
            collision,
            ~moved,
            ~aligned,
            ~low,
            ~free[480],
            reasons > 0,
            ~stable,
        ],
        [1, 2, 3, 4, 5, 6, 7, 8, 10, 9],
        default=0,
    )
    result = dict(
        grasp=grasp,
        lift=lift,
        transport=moved & (margin[384] >= 0),
        aligned=aligned,
        lowered=low,
        detached=free[480],
        stable=stable,
        drop=drop,
        collision=collision,
        aborted=reasons != 0,
        preblocked=pre,
        transfer_started=~pre,
        empty_start=~pre & ~grip[240],
        success=code == 0,
        code=code,
        abort=reasons,
        abort_tick=ticks,
    )
    return result, dict(
        rim_margin_mm=clear * 1000,
        release_margin_mm=margin[432] * 1000,
        release_bottom_mm=(floor[432] - 0.008) * 1000,
        landing_error_mm=np.linalg.norm(p[-1, :, :2] - [0.3, 0.13], axis=1) * 1000,
        lift_height_mm=(p[240, :, 2] - side / 2) * 1000,
        carried_fraction=carried,
    )


def verify_material(rows, rb):
    m = rows[:, 7]
    expected = np.column_stack(
        [
            rows[:, 0],
            rows[:, 7:10],
            np.array(
                [np.diag([a * s * s / 6] * 3).ravel() for a, s in zip(m, rows[:, 0])]
            ),
            np.zeros(len(m)),
        ]
    )
    require(
        np.allclose(rb[:, :4], expected[:, :4], atol=1e-6, rtol=1e-6),
        "wrong input physics",
    )
    require(
        np.allclose(rb[:, 4:], expected[:, 4:], atol=1e-10, rtol=1e-4),
        "wrong cube inertia or restitution",
    )


def policy_check(t, cmd, sensed, actor_inputs, actions, g, camera):
    # Only the first approach and dimensions can use an external estimate.
    n = len(sensed)
    sense = np.zeros((6, n, 18), dtype="f8")
    for j, k in enumerate((0, 96, 144, 240, 384, 432)):
        y = sense[j]
        y[:, 0:2] = (t[k, :, 8:10] - [0.3, -0.13]) / [0.040, 0.045]
        q = t[k, :, 11:15]
        # Use the raw measured float32 quaternion for observed yaw. A toppled
        # cube with a nearly vertical local X axis has ill-conditioned heading.
        a, b, z, w = q.T
        yaw = np.arctan2(2 * (w * z + a * b), 1 - 2 * (b * b + z * z)).astype("f8")
        if j == 0:
            if camera is not None:
                y[:, :2] = camera[:, 4:6] / [0.040, 0.045]
                yaw = camera[:, 6].astype("f8")
            yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        y[:, 2] = yaw / np.deg2rad(40)
        y[:, 3] = (t[k, :, 10] - 0.02) / 0.12
        y[:, 4] = (t[k, :, 6] - t[k, :, 7]) / 0.07
        y[:, 5] = (cmd[k - 1, :, 6] - cmd[k - 1, :, 7]) / 0.07 if k else 1
        y[:, 6] = (t[k, :, 9] - 0.13) / 0.26
        y[:, 7] = k / 48 / 13
        y[:, 8:14] = t[k, :, :6] / 2
        y[:, 14:] = (sensed - [0.04, 0.145, 0.12, 0.08]) / [0.01, 0.04, 0.028, 0.014]
    obs_error = abs(sense - actor_inputs)
    # A wrapped yaw near the branch cut is a valid post-approach measurement.
    obs_error[1:, :, 2] = np.abs((obs_error[1:, :, 2] + 4.5) % 9 - 4.5)
    require(
        obs_error.max() < 1e-4,
        f"wrong policy input {obs_error.max()} at {np.unravel_index(obs_error.argmax(), obs_error.shape)}",
    )
    if g["method"] == "geometry":
        side, w, d, h = sensed.T
        z = np.clip(side - 0.004 + 0.25 * np.clip(h - 0.082, 0, 0.016), 0.022, 0.047)
        expected = np.column_stack(
            [
                sense[0, :, :3] * [40 / 55, 45 / 60, 40 / 48],
                (0.049 - side) / 0.024,
                (np.clip(z + h + 0.020, 0.115, 0.155) - 0.101) / 0.055,
                np.zeros(n),
                np.full(n, 0.115 / 0.175),
                (0.008 - 0.2 * np.clip(h - 0.08, 0, 0.012)) / 0.012,
                (side + np.clip(d - 0.094, 0.0055, 0.009) - 0.045) / 0.023,
            ]
        ).clip(-1, 1)
    else:
        import torch
        from scripts.place_policy_check import head, weights

        fn = folder_for(g["source"]) / (
            "initial.pt" if g["method"] == "initial" else "best.pt"
        )
        require(
            not fn.is_symlink() and g.get("sha256", digest(fn)) == digest(fn),
            "changed actor",
        )
        ck = torch.load(fn, map_location="cpu", weights_only=True)
        require(ck["seed"] == g["seed"], "wrong seed")
        w = weights(ck["agent"])
        cols = (
            (0, 1, 2),
            (14, 4),
            (4, 5, 17, 14),
            (3, 4),
            (3, 4, 6, 14, 15, 16, 17),
            (14, 16, 17),
        )
        if g["method"] == "legacy":
            cols = ((0, 1, 2), (3, 4), (4, 5), (3, 4), (3, 4, 6), (3, 4))
        expected = np.column_stack(
            [head(w, j, sense[j][:, fields]) for j, fields in enumerate(cols)]
        )
    err = float(abs(actions - expected).max())
    require(err < 4e-5, f"wrong actions {err}")
    return err


def check_group(path, g, solver, camera=None):
    filename = path / (g["stem"] + ".npz")
    require(filename.parent == path and not filename.is_symlink(), "untrusted trace")
    with np.load(filename, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    n = g["episodes"]
    t, v, f, cmd, dq, rows, sensed = [
        a[k]
        for k in (
            "states",
            "velocity",
            "force_n",
            "command",
            "command_velocity",
            "cases",
            "sensed",
        )
    ]
    require(a["hz"] == 120 and str(a["version"]) == "piper-domain-v4.1", "header")
    for x, shape in [
        (t, (673, n, 15)),
        (f, (673, n, 5)),
        (v, (673, n, 6)),
        (cmd, (672, n, 8)),
        (dq, (672, n, 8)),
        (rows, (n, 12)),
        (sensed, (n, 4)),
        (a["inputs"], (6, n, 18)),
        (a["actions"], (n, 9)),
    ]:
        require(x.shape == shape and np.isfinite(x).all(), "invalid data size or type")
    verify_material(rows, a["readback"])
    require(
        np.array_equal(sensed, (camera if camera is not None else rows)[:, :4]),
        "dimensions differ",
    )
    require(
        np.allclose(t[0, :, 8:10], rows[:, 4:6] + [0.30, -0.13], atol=2e-6),
        "reset position",
    )
    require(np.allclose(t[0, :, 10], rows[:, 0] / 2 + 0.001, atol=1e-6), "reset height")
    require(
        np.allclose(
            t[0, :, 11:],
            np.column_stack(
                [np.zeros((n, 2)), np.sin(rows[:, 6] / 2), np.cos(rows[:, 6] / 2)]
            ),
            atol=1e-6,
        ),
        "reset angle",
    )
    error = policy_check(t, cmd, sensed, a["inputs"], a["actions"], g, camera)
    events, metrics = recalculate(t, v, f, rows, sensed, g["guard"])
    for k, z in events.items():
        require(
            np.array_equal(z, a[k]),
            f"{filename.name} mismatch {k} {np.flatnonzero(z != a[k])[:6]}",
        )
        if k in NAMES:
            require(int(z.sum()) == g["counts"][k], f"totals {k}")
    for k, z in metrics.items():
        require(np.allclose(z, a[k], atol=0.0002, rtol=1e-5), k)
    require(g["successes"] == int(events["success"].sum()), "success count")
    for k, field, table in (("code", "failures", FAIL), ("abort", "aborts", REASONS)):
        counts = Counter(events[k])
        require(
            {name: counts[j] for j, name in enumerate(table) if j} == g[field], field
        )
    idx = events["abort_tick"]
    active = np.flatnonzero(idx >= 0)
    drift = np.zeros(n)
    if len(active):
        # Every target after an abort must equal the last issued command. The
        # real joint states can still coast, which is measured independently.
        for j in active:
            k = idx[j]
            require(
                np.all(cmd[k:, j] == cmd[k - 1, j]) and np.all(dq[k:, j] == 0),
                "motion command after stop",
            )
        points = solver.fk(t[:, active, :6].reshape(-1, 6).astype("f8"))[0].reshape(
            len(t), len(active), 3
        )
        for i, j in enumerate(active):
            k = idx[j]
            drift[j] = (
                np.linalg.norm(points[k:, i, :2] - points[k, i, :2], axis=1).max()
                * 1000
            )
    attempted = np.max(abs(cmd[240:280, :, :6] - cmd[239, :, :6]), axis=(0, 2)) > 1e-6
    require(
        not np.any(attempted & events["preblocked"]), "transfer after preflight abort"
    )
    require(np.all(attempted[(idx < 0) | (idx > 280)]), "unissued transfer")
    return rows, dict(
        stem=g["stem"],
        sha256=digest(filename),
        episodes=n,
        verified=True,
        actor_error=error,
        stopped=len(active),
        max_xy_after_stop_mm=float(drift.max()),
        drift_mm=drift.round(5).tolist(),
        empty_starts=int(events["empty_start"].sum()),
    )


def stage_check(path, allrows):
    with np.load(path / "colliders.npz", allow_pickle=False) as archive:
        require(
            np.array_equal(archive["truth"], allrows[:, :4]),
            "wrong collider assignment",
        )
        require(
            np.allclose(archive["physics_side"], allrows[:, 0], atol=2e-6),
            "wrong physical size",
        )
        dims = archive["resolved"]
    require(dims.shape == (len(allrows), 6, 6), "missing walls")
    for values, (s, w, d, h) in zip(dims, allrows[:, :4]):
        known = [
            [s, s, s],
            [w + 0.016, d + 0.016, 0.008],
            [0.008, d + 0.016, h - 0.008],
            [w, 0.008, h - 0.008],
        ]
        require(
            np.allclose(values[:, :3], known + known[2:4], atol=2e-7),
            "wrong USD collider",
        )
        expect = np.array(
            [
                [0.3, 0.13, 0.004],
                [0.296 - w / 2, 0.13, 0.004 + h / 2],
                [0.3, 0.126 - d / 2, 0.004 + h / 2],
                [0.304 + w / 2, 0.13, 0.004 + h / 2],
                [0.3, 0.134 + d / 2, 0.004 + h / 2],
            ]
        )
        require(np.allclose(values[1:, 3:], expect, atol=2e-7), "wrong wall pose")


def check_learning(path, c, r):
    from .cases import training_data
    import json

    n = 3 * c["envs"] // 4
    metrics = [
        json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()
    ]
    require(
        len(metrics) == c["iterations"] and r["training_episodes"] == len(metrics) * n,
        "training budget",
    )
    expected_trials = 0
    for k, m in enumerate(metrics, start=r["base"] + 1):
        require(m["iteration"] == k, "missing training step")
        with np.load(path / f"train_{k:04d}.npz", allow_pickle=False) as a:
            rows = a["cases"]
            require(
                np.array_equal(
                    rows,
                    training_data(c["envs"], c["seed"], k, c["profile"], c["variant"])[
                        :n
                    ],
                ),
                "wrong training schedule",
            )
            verify_material(rows, a["readback"])
            ticks = a["abort_tick"]
            mask = (ticks < 0) | (
                ticks > np.array([0, 96, 144, 240, 384, 432])[:, None]
            )
            require(
                np.array_equal(mask, a["mask"]) and not a["rewards"][~mask].any(),
                "credit after stop",
            )
            require(
                np.isfinite(a["actions"]).all() and np.isfinite(a["rewards"]).all(),
                "bad training data",
            )
            require(
                abs(m["success_rate"] - (a["code"] == 0).mean()) < 1e-6
                and abs(m["reward"] - a["rewards"].sum(0).mean()) < 0.0001,
                "training metric",
            )
            expected_trials += len(rows)
    require(digest(path / "best.pt") == r["policy_sha256"], "model hash")
    return expected_trials


def audit(folder):
    from pxr import Usd
    from simulation.batch_ik import BatchIK
    from simulation.sim_ik import IK

    from .cases import training_data, evaluation_data, sensor_data

    c = get(folder / "config.json")
    learning = c["action"] in ("train", "resume")
    r = get(folder / "result.json")
    train_count = 0
    if learning:
        allrows = training_data(c["envs"], c["seed"], 0, c["profile"], c["variant"])
        train_count = check_learning(folder, c, r)
        require(
            len(r["groups"]) == 1 and r["successes"] == r["groups"][0]["successes"],
            "missing dev rollout",
        )
    else:
        allrows = evaluation_data(c, 0)
        require(len(c["schedule"]) == len(r["groups"]), "incomplete comparison")
    stage_check(folder, allrows)
    previous = get(folder / "audit.json")

    require(
        r["task"] == "domain" and r["evaluation"] == "piper-domain-v4.1",
        "expected domain task",
    )
    solver = BatchIK(IK(Usd.Stage.Open(str(folder / "arm.usda"))))
    table = []
    by_batch = {}
    for i, g in enumerate(r["groups"]):
        require(g["stem"] == f"stage_{i:03d}", "unrecognized group name")
        if not learning:
            require(
                all(v == g[k] for k, v in c["schedule"][i].items()),
                "wrong controller order",
            )
        expected = (
            allrows[3 * c["envs"] // 4 :]
            if learning
            else evaluation_data(c, g["batch"])
        )
        camera = sensor_data(c, expected) if g.get("vision") else None
        rows, row = check_group(folder, g, solver, camera)
        require(np.array_equal(expected, rows), "unexpected episode")
        if previous:
            require(
                previous["groups"][i]["sha256"] == row["sha256"],
                "recorded file changed",
            )
        key = g.get("batch", 0)
        if key in by_batch:
            require(np.array_equal(by_batch[key], rows), "unmatched conditions")
        by_batch[key] = rows
        table.append(row)
    require(len(table) > 0, "no data")
    info = dict(
        verified=True,
        training_checked=train_count,
        episodes=sum(g["episodes"] for g in table),
        groups=table,
        max_actor_error=max(g["actor_error"] for g in table),
        stopped=sum(g["stopped"] for g in table),
    )
    print(
        folder.name,
        "OK",
        info["episodes"],
        "stopped",
        info["stopped"],
        "max action error",
        info["max_actor_error"],
    )
    return info


if __name__ == "__main__":
    import sys
    from records import put
    from runner import active

    key = sys.argv[1]
    folder = folder_for(key)
    if key != active() or (folder / "audit.json").exists():
        raise SystemExit("use scripts.audit for a read-only audit")
    report = audit(folder)
    put(folder / "audit.json", report)
