"""Validate a boundary run from recorded physics and network weights."""

import argparse
from collections import Counter
import hashlib

import numpy as np
import torch
from evaluation.placement import VERSION, CODES
from records import get, put
from runner import folder_for
from .edge_cases import N, SEEDS, BASE, ERRORS, poses, cells, stem, perturbation
from .place_study import digest
from .place_policy_check import require, checkpoint, weights, head, reconstruct
from .place_audit import verify_trace, recalculate
from .place_sensitivity import DIAGONAL
from .place_validation import FIELDS, STUDY, BOOK, csv_write


def action_check(t, method, w, offset, actions):
    raw = t.astype("f8")
    expected = reconstruct(raw, w, method)
    if method == "policy":
        position = raw[0, :, 8:10] - [0.30, -0.13]
        yaw = 2 * np.arctan2(raw[0, :, 13], raw[0, :, 14])
        observed = np.column_stack([position, yaw]) / [0.04, 0.045, np.deg2rad(40)]
        expected[:, :3] = head(w, 0, observed + offset)
    diff = float(np.max(np.abs(actions - expected)))
    require(diff < 2e-5, f"wrong approach or follow-up actions: {diff}")
    return diff


def check_group(folder, book, cell, item):
    label, seed, tag = cell
    prefix = stem(label, seed)
    key = book["train"][tag] if tag else ""
    method = "policy" if tag else "geometry"
    require(
        (item["label"], item["seed"], item["source"]) == (label, seed, key),
        "wrong group",
    )
    require(
        item["episodes"] == N and item["evaluation"] == VERSION,
        "wrong budget or version",
    )
    trials = get(folder / (prefix + ".json"))
    trace = folder / (prefix + ".npz")
    cases, states = verify_trace(trace, trials, VERSION, method)
    require(np.array_equal(cases, poses()), "grid differs")
    w = {}
    if tag:
        path = folder_for(key) / "best.pt"
        require(digest(path) == book["models"][tag], "checkpoint changed")
        w = weights(checkpoint(path)["agent"])
    with np.load(trace, allow_pickle=False) as z:
        obs = z["offset"]
        require(np.array_equal(obs, perturbation(label)), "wrong error")
        diff = action_check(states, method, w, obs, z["actions"])
        vel = z["velocity"]
        force = z["force_n"]
    alt = []
    for i in range(0, N, 64):
        ix = slice(i, i + 64)
        alt.extend(
            recalculate(states[:, ix], vel[:, ix], force[:, ix], grip_max=DIAGONAL)[
                "code"
            ].tolist()
        )
    table = {k: sum(int(x[k]) for x in trials) for k in FIELDS}
    require(len(trials) == N and item["counts"] == table, "counts differ")
    failures = Counter(CODES[r["code"]] for r in trials)
    require(all(item["failures"][k] == failures[k] for k in CODES[1:]), "failure tally")
    require(
        all(not row["success"] or code == 0 for row, code in zip(trials, alt)),
        "non-monotone re-score",
    )
    meta = dict(condition=label, seed=seed, source=key)
    result = dict(
        **meta,
        n=N,
        **table,
        diagonal=alt.count(0),
        **{"first_" + k: failures[k] for k in CODES[1:]},
        actor_max_abs=diff,
        trace_sha256=digest(trace),
    )
    data = []
    for i, row in enumerate(trials):
        offset = obs[i] * [40, 45, 40]
        data.append(
            dict(
                **meta,
                index=i,
                dx_mm=round(float(1000 * cases[i, 0]), 3),
                dy_mm=round(float(1000 * cases[i, 1]), 3),
                yaw_deg=round(float(np.rad2deg(cases[i, 2])), 3),
                error_x_mm=round(offset[0], 3),
                error_y_mm=round(offset[1], 3),
                error_yaw_deg=round(offset[2], 3),
                outcome=CODES[row["code"]],
                diagonal_outcome=CODES[alt[i]],
                **{k: int(row[k]) for k in FIELDS},
            )
        )
    return result, data


def aggregate(groups):
    metrics = {}
    for label in (*BASE, *ERRORS, "geometry"):
        subset = [r for r in groups if r["condition"] == label]
        require(
            [r["seed"] for r in subset]
            == ([None] if label == "geometry" else list(SEEDS)),
            "missing cells",
        )
        counts = {
            k: sum(r[k] for r in subset)
            for k in ("n", *FIELDS, "diagonal", *["first_" + c for c in CODES[1:]])
        }
        metrics[label] = dict(**counts, by_seed=[r["success"] for r in subset])
    return metrics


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
    require(state.get("edge_probe"), "not a boundary probe")
    book = get(f / "manifest.json")
    require(book == get(BOOK), "different study")
    groups = get(f / "result.json")["edge_groups"]
    schedule = list(cells())
    require(len(groups) == len(schedule) == 46, "incomplete run")
    rows = []
    samples = []
    for i, (cell, item) in enumerate(zip(schedule, groups)):
        if (f / "STOP").exists():
            return
        if state["status"] == "running":
            put(
                f / "progress.json",
                dict(
                    phase="기록 대조 · 손끝 명령과 접촉",
                    iteration=i,
                    total=len(schedule),
                ),
            )
        row, records = check_group(f, book, cell, item)
        rows.append(row)
        samples.extend(records)
    require(len(samples) == 5888, "different sample count")
    stats = aggregate(rows)
    report = dict(
        verified=True,
        id=args.key,
        poses_sha256=hashlib.sha256(poses().tobytes()).hexdigest(),
        version=VERSION,
        episodes=len(samples),
        seeds=SEEDS,
        totals=stats,
        max_actor_abs=max(r["actor_max_abs"] for r in rows),
    )
    print(
        "boundary audit",
        report["episodes"],
        "command deviation",
        report["max_actor_abs"],
    )
    for name, v in stats.items():
        print(
            name,
            v["by_seed"],
            "pass",
            v["success"],
            "settled",
            v["stable"],
            "collision",
            v["collision"],
            "drop",
            v["drop"],
        )
    if args.publish:
        prior = get(f / "audit.json")
        require(
            state["status"] == "completed" and prior["totals"] == stats, "different run"
        )
        out = STUDY / "placement_edges.json"
        require(
            not out.exists() or get(out)["id"] == args.key,
            "published run already exists",
        )
        report.update(
            wall_seconds=state["end"] - state["start"],
            peak_gpu_total_used_mib=state["peak_gpu_total_used_mib"],
        )
        csv_write(STUDY / "placement_edges.csv", rows)
        put(out, report)
    elif state["status"] == "running" and not (f / "audit.json").exists():
        csv_write(f / "edge_summary.csv", rows)
        csv_write(f / "edge_trials.csv", samples)
        put(f / "audit.json", report)
    else:
        require(get(f / "audit.json")["totals"] == stats, "audit mismatch")


if __name__ == "__main__":
    main()
