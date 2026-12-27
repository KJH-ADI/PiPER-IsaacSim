"""Print development benchmark evidence from local records without writing any files."""

from records import get, RUNS
from runner import folder_for, ID
import csv
import sys


def compare():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "seed",
            "span_mm",
            "model",
            "eval",
            "n",
            "selected_step",
            "train_episodes",
            "train_seconds",
            "train_wall_seconds",
            "gpu_host_peak_mib",
            "probe",
            "wide",
            "stress",
            "stress_masked_y",
            "stress_constant",
            "stress_drops",
        ]
    )
    for d in sorted(RUNS.iterdir()):
        if (
            not ID.fullmatch(d.name)
            or d.is_symlink()
            or not (d / "paired_trials.json").is_file()
        ):
            continue
        if get(d / "state.json")["status"] != "completed":
            continue
        cfg = get(d / "config.json")
        res = get(d / "result.json")
        model = folder_for(res["source"])
        mc = get(model / "config.json")
        state = get(model / "state.json")
        train = get(model / "result.json")
        if not (
            cfg["seed"] == 2718
            and cfg["envs"] == 64
            and mc["mode"] == "train"
            and mc["iterations"] == 20
            and mc["envs"] == 64
            and (mc["lr"], mc["reach"], mc["grasp"], mc["lift"]) == (0.003, 1, 2, 4)
            and res["evaluation"] == "bilateral-lift-v2"
        ):
            continue
        diags = res["diagnostics"]
        if "stress" not in diags:
            continue
        writer.writerow(
            [
                mc["seed"],
                mc["span_mm"],
                model.name,
                d.name,
                res["episodes"],
                res["checkpoint_iteration"],
                train["training_episodes"],
                round(train["training_seconds"], 2),
                round(state["end"] - state["start"], 2),
                state["peak_gpu_total_used_mib"],
                res["successes"],
                *[
                    diags[name]["successes"]
                    for name in ("wide", "stress", "stress_masked_y", "stress_constant")
                ],
                diags["stress"]["failures"]["drop"],
            ]
        )


if __name__ == "__main__":
    compare()
