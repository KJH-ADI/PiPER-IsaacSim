"""Exploratory contact timing, after observing the direction-only policy's tray contacts."""

import argparse

import numpy as np

from records import get
from runner import folder_for
from evaluation.placement import PHASES, TICKS
from .place_policy_check import require
from .place_validation import BOOK, STUDY, csv_write


def review(states, force):
    # The original judge excludes sample 0. Multiple sensors can activate in one trial.
    contact = force[1:, :, 2:] > 0.10
    hit = contact.any((0, 2))
    first = 1 + contact.any(2).argmax(0)
    lift = 5 * TICKS
    after = hit & (first > lift)
    has_load = force[lift, :, :2].min(1) > 0.02
    high = states[lift, :, 10] >= 0.09
    at_phase = (first - 1) // TICKS
    return hit, dict(
        table=int(contact[:, :, 0].any(0).sum()),
        tray=int(contact[:, :, 1].any(0).sum()),
        arm_or_residual=int(contact[:, :, 2].any(0).sum()),
        first_by_lift=int((hit & ~after).sum()),
        after_lift_without_both=int((after & ~has_load).sum()),
        after_lift_with_both_low=int((after & has_load & ~high).sum()),
        after_lift_with_both_high=int((after & has_load & high).sum()),
        **{
            "first_" + phase: int(((at_phase == i) & hit).sum())
            for i, phase in enumerate(PHASES)
        },
    )


def audit(book):
    for tag, key in book["test"].items():
        folder = folder_for(key)
        if get(folder / "state.json")["status"] != "completed":
            continue
        result = get(folder / "result.json")
        for method in result["recorded_methods"]:
            main = method == "policy"
            episodes = get(folder / ("episodes.json" if main else method + ".json"))
            with np.load(
                folder / ("replay.npz" if main else f"trace_{method}.npz"),
                allow_pickle=False,
            ) as z:
                hit, values = review(z["states"], z["force_n"])
            require(
                hit.tolist() == [r["collision"] for r in episodes],
                "contact event differs",
            )
            require(
                int(hit.sum()) == sum(values["first_" + p] for p in PHASES),
                "phase count differs",
            )
            yield dict(
                test_id=key,
                model_seed=result["model_seed"],
                condition=result["randomization"],
                method=method,
                episodes=len(episodes),
                collisions=int(hit.sum()),
                failed_grasp_and_collision=sum(
                    1 for r in episodes if r["collision"] and not r["grasp"]
                ),
                **values,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    book = get(BOOK)
    data = list(audit(book))
    if args.save:
        report = get(STUDY / "placement_summary.json", {})
        require(
            report.get("verified")
            and report["test_ids"] == book["test"]
            and len(data) == 60,
            "verify the main study first",
        )
        csv_write(STUDY / "placement_contacts.csv", data)
    for category in (
        "fixed",
        "xy",
        "yaw",
        "xy_yaw",
        "mask_xy",
        "mask_yaw",
        "zero_transfer",
    ):
        group = [
            q
            for q in data
            if (q["condition"] if q["method"] == "policy" else q["method"]) == category
        ]
        if not group:
            continue
        totals = {k: sum(r[k] for r in group) for k in list(group[0])[4:]}
        print(category, {k: v for k, v in totals.items() if v})


if __name__ == "__main__":
    main()
