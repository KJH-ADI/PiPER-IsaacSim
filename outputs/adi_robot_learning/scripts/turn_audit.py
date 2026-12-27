"""Recalculate the full-turn trials, including the unmodified reset and all nine commands."""

import argparse
import hashlib
from collections import Counter

import numpy as np
import torch

from evaluation.placement import VERSION, CODES
from records import get, put
from runner import folder_for
from .place_audit import verify_trace, recalculate
from .place_policy_check import (
    require,
    checkpoint,
    weights,
    head,
    reconstruct,
    SCALE,
    generate,
)
from .place_study import digest, study_hashes, PLAN
from .place_sensitivity import DIAGONAL
from .place_validation import FIELDS, STUDY, BOOK, csv_write
from .turn_study import (
    N,
    SEEDS,
    BATCHES,
    CONDITIONS,
    GROUPS,
    POSE_SEED,
    blocks,
    stem,
    poses,
    signature,
)


def nearest_side(rad):
    # Independent of the modulo expression on the GPU. Ties map to -45 degrees.
    angle = np.arctan2(np.sin(4 * rad), np.cos(4 * rad)) / 4
    return np.where(angle >= np.pi / 4 - 1e-12, angle - np.pi / 2, angle)


def check_actions(t, label, w, first, actions):
    t = t.astype("f8")
    pos = t[0, :, 8:10] - [0.30, -0.13]
    x, y, z, q = t[0, :, 11:15].T
    yaw = np.arctan2(2 * (x * y + q * z), 1 - 2 * (y * y + z * z))
    observed = yaw if label == "raw" else nearest_side(yaw)
    inp = np.column_stack((pos, observed)) / SCALE
    require(np.max(np.abs(inp - first)) < 2e-5, "wrong yaw encoding")
    geometric = label == "geometry"
    expected = reconstruct(t, w, "geometry" if geometric else "policy")
    if geometric:
        expected[:, 2] = observed / np.deg2rad(48)
    else:
        expected[:, :3] = head(w, 0, inp)
    diff = float(np.max(np.abs(expected - actions)))
    require(diff < 2e-5, f"unexpected actor discrepancy {diff}")
    return diff


def check_group(f, book, cell, g, starts):
    batch, label, seed, tag = cell
    prefix = stem(batch, label, seed)
    key = book["train"][tag] if tag else ""
    require(
        (g["batch"], g["label"], g["seed"], g["source"]) == (batch, label, seed, key),
        "group changed",
    )
    require(g["episodes"] == N and g["evaluation"] == VERSION, "protocol mismatch")
    trials = get(f / (prefix + ".json"))
    path = f / (prefix + ".npz")
    cases, states = verify_trace(path, trials, VERSION, "policy")
    require(np.array_equal(cases, starts), "wrong start")
    require(
        np.allclose([r["yaw_deg"] for r in trials], np.rad2deg(cases[:, 2]), atol=1e-4),
        "yaw mismatch",
    )
    require(
        np.allclose(
            [[r["x_m"], r["y_m"]] for r in trials],
            cases[:, :2] + [0.30, -0.13],
            atol=1e-4,
        ),
        "xy mismatch",
    )
    w = {}
    if tag:
        pt = folder_for(key) / "best.pt"
        require(digest(pt) == book["models"][tag], "checkpoint changed")
        w = weights(checkpoint(pt)["agent"])
    with np.load(path, allow_pickle=False) as z:
        first = z["initial_input"]
        diff = check_actions(states, label, w, first, z["actions"])
        vel = z["velocity"]
        loads = z["force_n"]
    alt = []
    for i in range(0, N, 64):
        j = slice(i, i + 64)
        alt.extend(
            recalculate(states[:, j], vel[:, j], loads[:, j], grip_max=DIAGONAL)[
                "code"
            ].tolist()
        )
    counts = {k: sum(int(t[k]) for t in trials) for k in FIELDS}
    outcomes = Counter(CODES[t["code"]] for t in trials)
    require(
        len(trials) == N
        and counts == g["counts"]
        and counts["success"] == g["successes"],
        "event mismatch",
    )
    require(
        all(g["failures"][name] == outcomes[name] for name in CODES[1:]),
        "failure mismatch",
    )
    require(
        all(not t["success"] or c == 0 for t, c in zip(trials, alt)), "width regression"
    )
    meta = dict(batch=batch, condition=label, seed=seed, source=key)
    record = dict(
        **meta,
        n=N,
        **counts,
        diagonal=alt.count(0),
        actor_max_abs=diff,
        trace_sha256=digest(path),
        result_sha256=digest(f / (prefix + ".json")),
    )
    rows = []
    angle = np.rad2deg(nearest_side(cases[:, 2].astype("f8")))
    for i, t in enumerate(trials):
        a = t["actions"]
        rows.append(
            dict(
                **meta,
                index=batch * N + i,
                dx_mm=float(cases[i, 0]) * 1000,
                dy_mm=float(cases[i, 1]) * 1000,
                yaw_deg=t["yaw_deg"],
                square_deg=float(angle[i]),
                input_deg=float(first[i, 2]) * 40,
                target_deg=48 * a["align_yaw"],
                outcome=CODES[t["code"]],
                diagonal_outcome=CODES[alt[i]],
                **{k: int(t[k]) for k in FIELDS},
            )
        )
    return record, rows


def aggregate(rows):
    total = {}
    indexed = {}
    for name in (*CONDITIONS, "geometry"):
        r = [v for v in rows if v["condition"] == name]
        seeds = SEEDS if name != "geometry" else (None,)
        index = {(v["seed"], v["index"]): v["success"] for v in r}
        require(len(index) == len(r) == len(seeds) * BATCHES * N, "incomplete data")
        indexed[name] = index
        outside = [v for v in r if abs(v["square_deg"]) > 40]
        raw_outside = [v for v in r if abs(v["yaw_deg"]) > 40]
        total[name] = dict(
            n=len(r),
            **{k: sum(v[k] for v in r) for k in FIELDS},
            by_seed=[sum(index[s, i] for i in range(N * BATCHES)) for s in seeds],
            diagonal=sum(v["diagonal_outcome"] == CODES[0] for v in r),
            outside=len(outside),
            outside_success=sum(v["success"] for v in outside),
            raw_outside=len(raw_outside),
            raw_outside_success=sum(v["success"] for v in raw_outside),
            failures=dict(Counter(v["outcome"] for v in r if not v["success"])),
        )
    changes = Counter(x - indexed["raw"][key] for key, x in indexed["xy_yaw"].items())
    return total, dict(gain=changes[1], loss=changes[-1], same=changes[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    f = folder_for(args.key)
    state = get(f / "state.json")
    cfg = get(f / "config.json")
    require(
        state.get("turn_probe") and cfg["iterations"] == GROUPS and cfg["envs"] == N,
        "not full turn",
    )
    book = get(f / "manifest.json")
    require(book == get(BOOK) and book["files"] == study_hashes(), "model manifest")
    require(get(f / "turn_files.json") == signature(), "analysis code changed")
    coords = poses(cfg["seed"])
    unique = {tuple(r) for r in coords.tolist()}
    require(len(unique) == N * BATCHES, "duplicate poses")
    others = [
        generate(N * BATCHES, "test", PLAN["test"]["seed"]),
        generate(N, "development"),
    ]
    for s in SEEDS:
        for k in PLAN["labels"]:
            for i in range(1, PLAN["train"]["iterations"] + 1):
                others.append(generate(N, "train", s, i, k))
    require(
        not unique.intersection(map(tuple, np.concatenate(others).tolist())),
        "reused pose",
    )
    groups = get(f / "result.json")["turn_groups"]
    require(len(groups) == len(list(blocks())) == GROUPS, "budget")
    results = []
    data = []
    for i, (cell, g) in enumerate(zip(blocks(), groups)):
        if (f / "STOP").exists():
            return
        if state["status"] == "running":
            put(
                f / "progress.json",
                dict(phase="360° 자세와 9개 행동 재계산", iteration=i, total=GROUPS),
            )
        b = cell[0]
        stats, rows = check_group(f, book, cell, g, coords[b * N : (b + 1) * N])
        results.append(stats)
        data.extend(rows)
    totals, changes = aggregate(data)
    values = coords[:, 2].astype("f8")
    report = dict(
        verified=True,
        id=args.key,
        seed=cfg["seed"],
        version=VERSION,
        seeds=SEEDS,
        poses_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
        episodes=len(data),
        yaw_min_deg=float(np.rad2deg(values.min())),
        yaw_max_deg=float(np.rad2deg(values.max())),
        octants=np.histogram(values, bins=8, range=(-np.pi, np.pi))[0].tolist(),
        totals=totals,
        paired=changes,
        max_actor_abs=max(v["actor_max_abs"] for v in results),
    )
    print("verified", len(data), report["max_actor_abs"], changes)
    for k, v in totals.items():
        print(
            k,
            v["by_seed"],
            v["success"],
            "/",
            v["n"],
            "stable",
            v["stable"],
            "drop",
            v["drop"],
            "contact",
            v["collision"],
            "outside",
            v["outside_success"],
            "/",
            v["outside"],
        )
    if (
        state["status"] == "running"
        and not (f / "audit.json").exists()
        and not args.publish
    ):
        csv_write(f / "turn_summary.csv", results)
        csv_write(f / "turn_trials.csv", data)
        put(f / "audit.json", report)
    else:
        prior = get(f / "audit.json")
        require(
            state["status"] == "completed"
            and get(f / "audit.json")["totals"] == totals
            and prior["paired"] == changes,
            "summary mismatch",
        )
        if args.publish:
            target = STUDY / "placement_turn.json"
            require(
                cfg["seed"] == POSE_SEED
                and (not target.exists() or get(target)["id"] == args.key),
                "different study",
            )
            report.update(
                wall_seconds=state["end"] - state["start"],
                peak_gpu_total_used_mib=state["peak_gpu_total_used_mib"],
            )
            csv_write(STUDY / "placement_turn.csv", results)
            put(target, report)


if __name__ == "__main__":
    main()
