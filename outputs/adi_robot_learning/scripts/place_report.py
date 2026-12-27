"""Export evidence tables only after independent physics, action, and split checks pass."""

import hashlib
import numpy as np
import torch
from collections import defaultdict, Counter

from records import get, put
from runner import folder_for
from .place_validation import (
    audit_training,
    verified_test,
    csv_write,
    BOOK,
    PLAN,
    STUDY,
    ARMS,
    CONDS,
    FIELDS,
    overlap,
)
from .place_statistics import wilson, effect, stats, physical, summary, pose_bins
from .place_policy_check import require


def physical_samples(key):
    folder = folder_for(key)
    episodes = get(folder / "episodes.json")
    success = np.array([e["success"] for e in episodes], dtype=bool)
    with np.load(folder / "replay.npz", allow_pickle=False) as z:
        indicators = physical(z["states"], z["velocity"], z["force_n"], success)
    for metric in (
        "landing_error_mm",
        "release_bottom_mm",
        "rim_margin_mm",
        "carried_fraction",
    ):
        indicators[metric] = np.array([e[metric] for e in episodes if e["success"]])
    if success.any():
        require(
            np.allclose(
                indicators["landing_error_mm"],
                indicators["lateral_error_mm"],
                atol=0.0001,
            ),
            "centering error differs",
        )
    return indicators


def collect_checksums(book):
    files = {}
    for group in ("train", "test"):
        for key in book[group].values():
            directory = folder_for(key)
            for p in directory.iterdir():
                if (
                    p.suffix
                    in (".pt", ".npz", ".json", ".jsonl", ".csv", ".usda", ".mp4")
                    and not p.is_symlink()
                ):
                    with p.open("rb") as f:
                        files[key + "/" + p.name] = hashlib.file_digest(
                            f, "sha256"
                        ).hexdigest()
    return dict(sorted(files.items()))


def evaluate_all(tests):
    conditions = defaultdict(dict)
    measures = defaultdict(lambda: defaultdict(list))
    problems = defaultdict(Counter)
    records = []
    splits = []
    matched = []
    event_rows = []
    activities = {}
    common = tests[0]["paired"]["spawns"]
    bins = pose_bins(common)
    for exp in tests:
        key, tag, cfg, result = exp["key"], exp["tag"], exp["cfg"], exp["result"]
        mode = cfg["randomization"]
        seed = cfg["seed"]
        n = result["episodes"]
        actor = exp["activity"]
        activities[tag] = actor
        require(np.array_equal(exp["paired"]["spawns"], common), "different test poses")
        for field, values in physical_samples(key).items():
            measures[mode][field].extend(values.tolist())
        counts = exp["paired"]["arms"]
        for method, values in counts.items():
            m = mode if method == "policy" else method
            require(seed not in conditions[m], "duplicate arm")
            hits = np.array(values["success"], dtype=np.int32)
            conditions[m][seed] = hits
            r = result if method == "policy" else result["diagnostics"][method]
            require(len(hits) == n and sum(hits) == r["successes"], "wrong totals")
            problems[m].update(r["failures"])
            low, high = wilson(r["successes"], n)
            row = dict(
                seed=seed,
                condition=mode,
                method=method,
                model=exp["source"],
                test_id=key,
                selected_step=result["checkpoint_iteration"],
                successes=r["successes"],
                n=n,
                percent=100 * r["success_rate"],
                wilson_low_pct=100 * low,
                wilson_high_pct=100 * high,
                **{event: r["counts"][event] for event in FIELDS if event != "success"},
                **{"first_" + f: c for f, c in r["failures"].items()},
                mean_success_error_mm=r["success_landing_mm"],
                actor_max_abs=actor["max_abs_action_error"][method],
            )
            event_rows.append(row)
            if method == "policy":
                rec = {
                    **row,
                    **exp["cost"],
                    "suite_simulation_seconds": result["seconds"],
                    "arm_count": len(counts),
                    "reset_sha256": result["poses_sha256"],
                    "policy_sha256": result["policy_sha256"],
                }
                for label in ("command_mae", "measured_mae", "tracking_mae"):
                    for axis, error in zip(("x_mm", "y_mm", "yaw_deg"), actor[label]):
                        rec[label + "_" + axis] = error
                        measures[mode][label + "_" + axis].append(error)
                records.append(rec)
            for (axis, start, end), mask in bins.items():
                if not mask.any():
                    continue
                splits.append(
                    dict(
                        seed=seed,
                        condition=mode,
                        method=method,
                        axis=axis,
                        low=start,
                        high=end,
                        hits=int(hits[mask].sum()),
                        n=int(mask.sum()),
                        pct=float(hits[mask].mean() * 100),
                    )
                )
        for i, pose in enumerate(common):
            matched.append(
                dict(
                    seed=seed,
                    condition=mode,
                    test_id=key,
                    index=i,
                    dx_mm=pose[0] * 1000,
                    dy_mm=pose[1] * 1000,
                    yaw_deg=np.rad2deg(pose[2]),
                    **{m: (counts[m]["code"][i] if m in counts else "") for m in ARMS},
                )
            )
    keys = (*CONDS, *ARMS[1:])
    require(set(conditions) == set(keys), "unexpected comparison arm")
    matrices = {k: np.stack([conditions[k][s] for s in PLAN["seeds"]]) for k in keys}
    rates = {k: stats(x) for k, x in matrices.items()}
    angles = {}
    for k, a in matrices.items():
        angles[k] = [
            dict(low=lo, high=hi, n_per_seed=int(mask.sum()), **stats(a[:, mask]))
            for (axis, lo, hi), mask in bins.items()
            if axis == "angle_deg" and mask.any()
        ]
    aggregate = {
        mode: {
            metric: summary(values) for metric, values in data.items() if len(values)
        }
        for mode, data in measures.items()
    }
    contrasts = {}
    contrast_rows = []
    for k in keys:
        if k == "xy_yaw":
            continue
        v = effect(matrices["xy_yaw"], matrices[k], **PLAN["bootstrap"])
        contrasts["full_minus_" + k] = v
        for j, seed in enumerate(PLAN["seeds"]):
            contrast_rows.append(
                dict(
                    seed=seed,
                    reference=k,
                    difference_pp=v["by_seed_pp"][j],
                    full_only=v["wins"][j],
                    reference_only=v["losses"][j],
                    same=v["ties"][j],
                    mean_difference_pp=v["delta_pp"],
                    crossed_low_pp=v["low_pp"],
                    crossed_high_pp=v["high_pp"],
                )
            )
    events = {}
    for name in keys:
        subset = [
            r
            for r in event_rows
            if (r["condition"] if r["method"] == "policy" else r["method"]) == name
        ]
        events[name] = {
            k: [next(r[k] for r in subset if r["seed"] == s) for s in PLAN["seeds"]]
            for k in FIELDS
            if k != "success"
        }
    report = dict(
        rates=rates,
        events=events,
        contrasts=contrasts,
        angles=angles,
        failures={k: dict(v) for k, v in problems.items()},
        measurements=aggregate,
        checks=activities,
        max_actor_abs=max(
            max(a["max_abs_action_error"].values()) for a in activities.values()
        ),
    )
    tables = dict(
        metrics=records,
        controls=event_rows,
        positions=splits,
        matched=matched,
        contrasts=contrast_rows,
    )
    return report, tables


def main():
    if not __debug__:
        raise RuntimeError("evidence requires Python assertions")
    torch.set_num_threads(1)
    book = get(BOOK)
    require(
        len(book["models"])
        == len(PLAN["labels"]) * len(PLAN["seeds"])
        == len(book["test"]),
        "finish the study before reporting",
    )
    train, _, spawns, _ = audit_training(book, save=True)
    tests = verified_test(book)
    require(
        not overlap(book, spawns) and not overlap(book, spawns, True),
        "exact test overlap",
    )
    report, items = evaluate_all(tests)
    from .place_sensitivity import compare
    from dashboard_data import widths

    gap_analysis, details = compare(tests, save=True)
    for key, methods in details.items():
        for method, flags in methods.items():
            require(
                [rec[0] for rec in widths(key, method)] == flags,
                "displayed width classification differs",
            )
    report["gap_analysis"] = gap_analysis
    procedures = dict(
        training=sum(r["training_episodes"] for r in train),
        development=sum(r["development_episodes"] for r in train),
        policy_test=sum(r["n"] for r in items["metrics"]),
        controls=sum(r["n"] for r in items["controls"] if r["method"] != "policy"),
        train_wall_seconds=sum(r["wall_seconds"] for r in train),
        train_loop_seconds=sum(r["training_seconds"] for r in train),
        eval_render_wall_seconds=sum(r["wall_seconds"] for r in items["metrics"]),
        eval_loop_seconds=sum(r["suite_simulation_seconds"] for r in items["metrics"]),
        gpu_device_peak_mib=max(
            r["total_peak_gpu_mib"] for r in train + items["metrics"]
        ),
        api_cost=sum(r["api_cost"] for r in train),
    )
    body = dict(
        verified=True,
        plan=book["plan"],
        poses_sha256=book["poses"],
        test_ids=book["test"],
        train_ids=book["train"],
        overlap={"train": 0, "dev": 0},
        cost=procedures,
        **report,
    )
    for label, table in items.items():
        csv_write(STUDY / ("placement_" + label + ".csv"), table)
    put(STUDY / "placement_sha256.json", collect_checksums(book))
    put(STUDY / "placement_summary.json", body)
    print("Verified", procedures)
    for name, v in report["rates"].items():
        print(name, v["by_seed"], round(v["mean_pct"], 3))
    print("Primary", report["contrasts"]["full_minus_fixed"])


if __name__ == "__main__":
    main()
