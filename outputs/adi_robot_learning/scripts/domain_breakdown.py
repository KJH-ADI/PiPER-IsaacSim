"""Describe timing of observed failures without changing a single pass/fail decision."""

import argparse
from collections import Counter
import numpy as np
from domain import study
from domain.audit import require, FAIL
from records import ROOT, get, put
from runner import folder_for
from scripts.place_study import digest
from scripts.domain_report import ordered, written, mean, quant

PHASES = [
    "approach",
    "descend",
    "close",
    "lift",
    "carry",
    "lower",
    "open",
    "retreat",
    "rest",
]
BOUNDARIES = [48, 96, 144, 240, 384, 432, 480, 528, 672]
TAGS = ["table", "tray", "arm_or_residual"]


def analyze(stage, config, group, number, key):
    with np.load(stage, allow_pickle=False) as z:
        s, f, x = z["states"], z["force_n"], z["cases"]
        codes, halt, stable = z["code"], z["abort_tick"], z["stable"]
        u = z["actions"]
        released = z["detached"]
        score = z["success"]
        collision = z["collision"]
        shift = z["landing_error_mm"]
    n = len(x)
    first = np.max(f[1:, :, 2:], axis=2) > 0.1
    event = np.where(first.any(0), first.argmax(0) + 1, -1)
    require(np.array_equal(event >= 0, collision), "different contacts")
    gap = s[:, :, 6] - s[:, :, 7]
    free = (gap > x[:, 0] + 0.004) & (f[:, :, :2].max(2) < 0.02)
    require(np.array_equal(free[480], released), "different separation")
    origin = np.where((~free).any(0), len(s) - np.argmax(~free[::-1], axis=0), 0)
    yaw_fold = ((np.rad2deg(x[:, 6].astype("f8")) + 45) % 90) - 45
    pos_abs = np.linalg.norm(u[:, :2] * [55, 60] - x[:, 4:6] * 1000, axis=1)
    rot = np.abs((u[:, 2].astype("f8") * 48 - yaw_fold + 45) % 90 - 45)
    pos_goal = np.linalg.norm(u[:, 5:7] * [60, 175] - [0, 115], axis=1)
    name = group["method"]
    for i in range(n):
        k = event[i]
        stage = PHASES[np.searchsorted(BOUNDARIES, k)] if k >= 0 else ""
        target = TAGS[int(np.argmax(f[k, i, 2:]))] if k >= 0 else ""
        yield dict(
            part=config["study"],
            id=key,
            scene_seed=config["seed"],
            index=i,
            group=number,
            method=name,
            model_seed=group["seed"],
            side_mm=x[i, 0] * 1000,
            box_depth_mm=x[i, 2] * 1000,
            rim_mm=x[i, 3] * 1000,
            mass_g=x[i, 7] * 1000,
            mu_s=x[i, 8],
            yaw_fold_deg=float(yaw_fold[i]),
            cmd_yaw_deg=u[i, 2] * 48,
            cmd_yaw_error_deg=rot[i],
            cmd_xy_error_mm=pos_abs[i],
            cmd_target_error_mm=pos_goal[i] if not 0 <= halt[i] <= 240 else None,
            gap_over_side_mm=float((gap[480, i] - x[i, 0]) * 1000),
            side_clear=int(gap[480, i] > x[i, 0] + np.float32(0.004)),
            force_left_n=f[480, i, 0],
            force_right_n=f[480, i, 1],
            no_touch=int((f[480, i, :2] < 0.02).all()),
            first_free_to_end_tick=int(origin[i]) if origin[i] < len(s) else None,
            first_collision_tick=int(k) if k >= 0 else None,
            phase=stage,
            contact=target,
            peak_n=float(f[1:, i, 2:].max()),
            stable=int(stable[i]),
            success=int(score[i]),
            first_failure=FAIL[codes[i]],
            abort_tick=int(halt[i]),
            landing_mm=shift[i],
        )


def describe(rows):
    failures = Counter(r["first_failure"] for r in rows)
    phases = Counter(r["phase"] for r in rows if r["phase"])
    contacts = Counter(r["contact"] for r in rows if r["contact"])
    rejected = [r for r in rows if r["first_failure"] == "not_open"]
    good = [r for r in rows if r["success"]]

    def avg(field, s):
        return mean([r[field] for r in s])

    return dict(
        episodes=len(rows),
        success=len(good),
        stable=sum(r["stable"] for r in rows),
        rejected_despite_rest=sum(r["stable"] and not r["success"] for r in rows),
        scenes_with_failures=len(
            {(r["id"], r["index"]) for r in rows if not r["success"]}
        ),
        yaw_command_mae_deg=avg("cmd_yaw_error_deg", rows),
        approach_command_mae_mm=avg("cmd_xy_error_mm", rows),
        yaw_above40_n=sum(abs(r["yaw_fold_deg"]) >= 40 for r in rows),
        yaw_above40_failed=sum(
            abs(r["yaw_fold_deg"]) >= 40 and not r["success"] for r in rows
        ),
        success_landing_mm=avg("landing_mm", good),
        failure_types=dict(failures),
        first_contacts=dict(contacts),
        collision_phases=dict(phases),
        not_open=len(rejected),
        not_open_force_only=sum(
            r["side_clear"] and not r["no_touch"] for r in rejected
        ),
        not_open_gap_only=sum(not r["side_clear"] and r["no_touch"] for r in rejected),
        not_open_both=sum(not r["side_clear"] and not r["no_touch"] for r in rejected),
        not_open_stable=sum(r["stable"] for r in rejected),
        not_open_later_free=sum(
            r["first_free_to_end_tick"] is not None
            and r["first_free_to_end_tick"] > 480
            for r in rejected
        ),
        not_open_median_delay_ms=quant(
            [
                (r["first_free_to_end_tick"] - 480) * 1000 / 120
                for r in rejected
                if r["first_free_to_end_tick"] is not None
            ],
            50,
        ),
    )


def study_results(out, parts=("primary", "stress")):
    book = get(study.BOOK)
    require(
        book["files"] == study.signature() and book["plan"] == study.PLAN,
        "frozen study required",
    )
    report = {}
    table = []
    exceptions = []
    for part in parts:
        allrows = []
        for _, key, cfg in ordered(book, part):
            d = folder_for(key)
            a = get(d / "audit.json")
            for i, g in enumerate(get(d / "result.json")["groups"]):
                if g["method"] == "initial":
                    continue
                stage = d / (g["stem"] + ".npz")
                require(digest(stage) == a["groups"][i]["sha256"], "changed stage")
                allrows.extend(analyze(stage, cfg, g, i, key))
        report[part] = {}
        for m in sorted(set(r["method"] for r in allrows)):
            selected = [r for r in allrows if r["method"] == m]
            stats = describe(selected)
            report[part][m] = stats
            for phase in PHASES:
                subset = [r for r in selected if r["phase"] == phase]
                line = dict(
                    part=part,
                    method=m,
                    phase=phase,
                    episodes=len(selected),
                    first_contacts=len(subset),
                )
                line.update(
                    {tag: sum(r["contact"] == tag for r in subset) for tag in TAGS}
                )
                table.append(line)
        bad = {
            (r["id"], r["index"])
            for r in allrows
            if not r["success"] and r["method"] in ("geometry", "ppo")
        }
        exceptions.extend(
            r
            for r in allrows
            if (r["id"], r["index"]) in bad and r["method"] in ("geometry", "ppo")
        )
        print(
            part,
            "verified",
            len(allrows),
            "traces,",
            len(bad),
            "distinct scenes with geometry or randomized PPO failures",
        )
    out.mkdir(exist_ok=True, parents=True)
    written(out, "contacts", table)
    written(out, "exceptions", exceptions)
    put(out / "domain_failures.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", action="store_true")
    args = p.parse_args()
    if args.primary:
        study_results(ROOT / ".runtime" / "domain_preview", ("primary",))
    else:
        study_results(ROOT / "research")
