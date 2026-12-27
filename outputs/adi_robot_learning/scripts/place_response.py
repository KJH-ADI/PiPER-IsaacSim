"""First-decision response on a fixed grid. These are commands, not rollouts."""

import argparse
from itertools import product

import numpy as np
import torch

from records import get
from runner import folder_for
from training.waypoint_ppo import PlaceAgent
from .place_policy_check import require, checkpoint, head, weights
from .place_study import PLAN, design, study_hashes, verified
from .place_validation import BOOK, STUDY, CONDS, csv_write

AXES = ("x_mm", "y_mm", "yaw_deg")
RANGES = (40, 45, 40)
AMPS = (55, 60, 48)
STEP = 5


def grid():
    values = [np.arange(-v, v + STEP, STEP) for v in RANGES]
    return np.stack(np.meshgrid(*values, indexing="ij"), axis=-1).astype("f8")


def describe(g, y):
    require(g.shape == y.shape and np.isfinite(y).all(), "incomplete command grid")
    for i, axis in enumerate(AXES):
        difference = np.diff(y, axis=i)
        delta = difference[..., i]
        error = np.abs(y[..., i] - g[..., i])
        require((np.diff(g, axis=i)[..., i] == STEP).all(), "bad step")
        yield dict(
            axis=axis,
            n=error.size,
            mae=float(error.mean()),
            p95=float(np.quantile(error, 0.95)),
            max_abs=float(error.max()),
            comparisons=delta.size,
            mean_delta=float(delta.mean()),
            mean_gain=float(delta.mean() / STEP),
            gain_p05=float(np.quantile(delta, 0.05) / STEP),
            gain_p95=float(np.quantile(delta, 0.95) / STEP),
            reversed_pct=float(100 * (delta < 0).mean()),
            **{
                "mean_abs_delta_" + name: float(np.abs(difference[..., j]).mean())
                for j, name in enumerate(AXES)
            },
        )


@torch.no_grad()
def probe(model):
    g = grid()
    x = (g / RANGES).reshape(-1, 3)
    independent = head(weights(model.state_dict()), 0, x)
    actual = torch.tanh(model.dist(0, torch.from_numpy(x).float()).mean).numpy()
    err = float(np.max(np.abs(independent - actual)))
    require(err < 2e-5, "NumPy and Torch first actions differ")
    return list(describe(g, (independent * AMPS).reshape(g.shape))), err


def analyze(book, partial=False):
    hashes = study_hashes()
    require(book["plan"] == PLAN and book["files"] == hashes, "study was changed")
    results = []
    seen = set()
    for tag, cfg in design():
        if partial and tag not in book["models"]:
            continue
        key = book["train"][tag]
        seed = cfg["seed"]
        require(verified(key, cfg, hashes) == book["models"][tag], "model differs")
        state = checkpoint(folder_for(key) / "best.pt")
        torch.manual_seed(seed)
        network = PlaceAgent().eval()
        if seed not in seen:
            initial, err = probe(network)
            seen.add(seed)
            results.extend(
                dict(
                    condition="initial",
                    seed=seed,
                    run="",
                    model_step=0,
                    max_actor_abs=err,
                    **r,
                )
                for r in initial
            )
        network.load_state_dict(state["agent"])
        selected, err = probe(network)
        results.extend(
            dict(
                condition=cfg["randomization"],
                seed=seed,
                run=key,
                model_step=state["step"],
                max_actor_abs=err,
                **r,
            )
            for r in selected
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--partial", action="store_true")
    group.add_argument("--save", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = analyze(get(BOOK), args.partial)
    for condition, axis in product(("initial", *CONDS), AXES):
        v = [r for r in rows if r["condition"] == condition and r["axis"] == axis]
        if not args.partial:
            require([r["seed"] for r in v] == PLAN["seeds"], "incomplete grid")
        if v:
            avg = {
                k: float(np.mean([r[k] for r in v]))
                for k in ["mae", "mean_delta", "reversed_pct"]
            }
            print(
                f"{condition:8} {axis:7} seeds={len(v)}  MAE {avg['mae']:.2f}  step {STEP} → {avg['mean_delta']:.2f}  reversed {avg['reversed_pct']:.2f}%"
            )
    if args.save:
        csv_write(STUDY / "placement_response.csv", rows)


if __name__ == "__main__":
    main()
