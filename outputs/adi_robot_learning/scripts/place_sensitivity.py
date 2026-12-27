"""Secondary analysis: distinguish a wide corner grip from a failed physical transfer.

The original scoring version and the policy never change. This pass reads recorded
observations, widening only the upper bound on the bilateral grip predicate.
"""

from collections import defaultdict
import numpy as np
from runner import folder_for
from records import get
from .place_policy_check import require
from .place_statistics import stats, effect, summary, pose_bins
from .place_audit import recalculate
from .place_validation import PLAN, CONDS, ARMS, csv_write, STUDY
from evaluation.placement import CODES

DIAGONAL = 0.040 * np.sqrt(2) + 0.002


def run(key, method="policy", cross_check=True):
    require(method in ARMS, "unknown method")
    folder = folder_for(key)
    main = method == "policy"
    data = get(folder / ("episodes.json" if main else method + ".json"))
    with np.load(
        folder / ("replay.npz" if main else f"trace_{method}.npz"), allow_pickle=False
    ) as z:
        t = z["states"]
        f = z["force_n"]
        v = z["velocity"]
        poses = z["spawns"]
    gap = t[:, :, 6].astype("f8") - t[:, :, 7]
    both = f[:, :, :2].min(axis=2) > 0.02
    fingers = f[:, :, :2].max(axis=2)
    good = both & (gap > 0.029)
    height = t[233:241, :, 10].min(0) >= 0.090
    low = t[240:385, :, 10].min(0) < 0.055

    def field(k):
        return np.array([row[k] for row in data])

    rm = field("rim_margin_mm") >= 2

    def classify(upper):
        supported = good & (gap < upper)
        grasp = supported[137:145].sum(axis=0) >= 6
        lift = grasp & height & supported[240] & (supported[233:241].sum(axis=0) >= 6)
        hold = supported[240:433]
        gap7 = np.lib.stride_tricks.sliding_window_view(~hold, 7, axis=0).all(-1).any(0)
        drop = lift & (gap7 | ~supported[432] | low)
        carried = lift & ~drop & (hold.mean(0) >= 0.95) & rm
        return np.select(
            [
                ~grasp,
                ~lift,
                drop,
                field("collision"),
                ~carried,
                ~field("aligned"),
                ~field("lowered"),
                ~field("detached"),
                ~field("stable"),
            ],
            range(1, 10),
            default=0,
        )

    base = classify(0.054)
    alt = classify(DIAGONAL)
    loose = classify(float("inf"))
    require(
        np.array_equal(base, field("code")),
        "supplementary check cannot reproduce the original",
    )
    require(not np.any((base == 0) & (alt != 0)), "wider grip threshold removed a pass")
    if cross_check:
        for i in range(0, len(data), 64):
            sub = slice(i, i + 64)
            independent = recalculate(
                t[:, sub], v[:, sub], f[:, sub], grip_max=DIAGONAL
            )
            require(
                np.array_equal(independent["code"], alt[sub]), "corner audit differs"
            )
    held = both[144]
    excessive = (gap[144] >= 0.054) & held
    # Pressure can persist past the nominal deadline, even if the cube settles later.
    late = (alt == 8) & field("stable")
    final_contact = 481 + np.where(
        (fingers[481:529] >= 0.02).any(0),
        48 - np.argmax(fingers[481:529][::-1] >= 0.02, axis=0),
        0,
    )
    # If no further sample reaches threshold after 4.0 s, index 481 is first free.
    late_ms = (final_contact - 480) * 1000 / 120
    return dict(
        original=base == 0,
        diagonal=alt == 0,
        no_upper=loose == 0,
        stable=field("stable"),
        code=alt,
        original_code=base,
        closed=held,
        wide=excessive,
        wide_recovered=excessive & (alt == 0) & (base != 0),
        late=late,
        late_contact=late & (fingers[480] >= 0.02),
        gap_mm=1000 * gap[144],
        force_n=f[144, :, :2].min(1),
        open_gap_mm=1000 * gap[480],
        late_ms=late_ms,
        re_lift_mm=(t[480:529, :, 10].max(0) - t[480, :, 10]) * 1000,
        collision=field("collision"),
        yaw_abs=np.abs(np.rad2deg(poses[:, 2])),
    )


def diagnostics(a):
    mask = a["closed"]
    return dict(
        original=int(a["original"].sum()),
        diagonal=int(a["diagonal"].sum()),
        no_upper=int(a["no_upper"].sum()),
        settled=int(a["stable"].sum()),
        n=len(mask),
        wide_at_grip=int(a["wide"].sum()),
        new_passes=int((a["diagonal"] & ~a["original"]).sum()),
        both_at_grip=int(mask.sum()),
        mean_n=float(np.mean(a["force_n"][mask])) if mask.any() else None,
        mean_width_mm=float(np.mean(a["gap_mm"][mask])) if mask.any() else None,
        release_late=int(a["late"].sum()),
        force_late=int(a["late_contact"].sum()),
        collision_event=int(a["collision"].sum()),
        **{k: int((a["code"] == j).sum()) for j, k in enumerate(CODES) if j},
    )


def compare(tests, save=False):
    by_name = defaultdict(dict)
    details = {}
    tallies = []
    entries = []
    by_angle = []
    group_masks = pose_bins(tests[0]["paired"]["spawns"])
    for exp in tests:
        key = exp["key"]
        seed = exp["cfg"]["seed"]
        mode = exp["cfg"]["randomization"]
        for method in exp["result"]["recorded_methods"]:
            a = run(key, method)
            name = mode if method == "policy" else method
            meta = dict(seed=seed, condition=mode, method=method, test_id=key)
            by_name[name][seed] = a
            tallies.append(dict(**meta, **diagnostics(a)))
            details.setdefault(key, {})[method] = a["code"].astype(int).tolist()
            for (axis, lo, hi), mask in group_masks.items():
                if axis != "angle_deg" or not mask.any():
                    continue
                sub = {k: v[mask] for k, v in a.items()}
                by_angle.append(
                    dict(**meta, min_deg=lo, max_deg=hi, **diagnostics(sub))
                )
            for i in np.where((a["original_code"] != a["code"]) | a["late"])[0]:
                entries.append(
                    dict(
                        **meta,
                        index=int(i),
                        yaw_abs_deg=float(a["yaw_abs"][i]),
                        before=CODES[a["original_code"][i]],
                        after=CODES[a["code"][i]],
                        stable=int(a["stable"][i]),
                        grip_width_mm=float(a["gap_mm"][i]),
                        grip_min_n=float(a["force_n"][i]),
                        open_width_mm=float(a["open_gap_mm"][i]),
                        late_contact=int(a["late_contact"][i]),
                        peak_rise_on_retract_mm=float(a["re_lift_mm"][i]),
                    )
                )
    scales = ("original", "diagonal", "no_upper", "stable")
    matrices = {
        key: {
            name: np.stack([v[seed][key] for seed in PLAN["seeds"]])
            for name, v in by_name.items()
        }
        for key in scales
    }
    rates = {
        k: {name: stats(x) for name, x in methods.items()}
        for k, methods in matrices.items()
    }
    sensitivity = {
        k: {
            ref: effect(methods["xy_yaw"], methods[ref], **PLAN["bootstrap"])
            for ref in ("fixed", "xy", "yaw", "mask_yaw", "geometry")
        }
        for k, methods in matrices.items()
    }
    common = []
    for other in ("xy", "mask_yaw", "fixed", "geometry"):
        for seed in PLAN["seeds"]:
            a = by_name["xy_yaw"][seed]
            b = by_name[other][seed]
            for angle in (0, 30):
                mask = a["closed"] & b["closed"] & (a["yaw_abs"] >= angle)
                if not mask.any():
                    continue
                common.append(
                    dict(
                        seed=seed,
                        reference=other,
                        min_angle=angle,
                        n=int(mask.sum()),
                        full_force_n=float(a["force_n"][mask].mean()),
                        other_force_n=float(b["force_n"][mask].mean()),
                        full_gap_mm=float(a["gap_mm"][mask].mean()),
                        other_gap_mm=float(b["gap_mm"][mask].mean()),
                        full_open_late=int(a["late"][mask].sum()),
                        other_open_late=int(b["late"][mask].sum()),
                    )
                )
    counts = {}
    for label in (*CONDS, *ARMS[1:]):
        mask = {
            k: np.concatenate([r[k] for r in by_name[label].values()])
            for k in next(iter(by_name[label].values()))
        }
        counts[label] = diagnostics(mask)
        if mask["late_contact"].any():
            counts[label]["late_rise_mm"] = summary(
                mask["re_lift_mm"][mask["late_contact"]]
            )
        long_angles = mask["yaw_abs"] >= 30
        counts[label]["angle_30_40"] = diagnostics(
            {k: v[long_angles] for k, v in mask.items()}
        )
    if save:
        csv_write(STUDY / "placement_gap.csv", tallies)
        csv_write(STUDY / "placement_gap_angles.csv", by_angle)
        if entries:
            csv_write(STUDY / "placement_gap_changed.csv", entries)
        csv_write(STUDY / "placement_forces.csv", common)
    return dict(
        upper_mm=DIAGONAL * 1000,
        rates=rates,
        contrasts=sensitivity,
        counts=counts,
        force_pairs=common,
    ), details


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="+")
    for key in p.parse_args().ids:
        a = run(key)
        print(key, diagnostics(a))
