"""Supplemental physical evaluation over the complete yaw circle, with the frozen models."""

import argparse

from records import ROOT
from runner import getlock
from .place_study import digest

N = 128
BATCHES = 3
POSE_SEED = 928361
SEEDS = (7, 19, 42, 73, 101)
CONDITIONS = ("fixed", "xy", "yaw", "xy_yaw", "raw")
GROUPS = BATCHES * (1 + len(SEEDS) * len(CONDITIONS))


def signature():
    names = [
        "scripts/" + n + ".py"
        for n in (
            "edge_study",
            "edge_worker",
            "turn_study",
            "turn_worker",
            "turn_audit",
            "place_audit",
            "place_policy_check",
            "place_sensitivity",
        )
    ]
    names.append("research/level3_turn_protocol.md")
    return {name: digest(ROOT / name) for name in names}


def blocks():
    for batch in range(BATCHES):
        yield batch, "geometry", None, None
        for j, seed in enumerate(SEEDS):
            r = (j + batch) % len(CONDITIONS)
            for label in CONDITIONS[r:] + CONDITIONS[:r]:
                mode = "xy_yaw" if label == "raw" else label
                yield batch, label, seed, f"{seed}-{mode}"


def stem(batch, label, seed):
    return f"turn_{batch}_{seed or 0}_{label}"


def poses(seed=POSE_SEED):
    import numpy as np

    rng = np.random.default_rng(np.random.SeedSequence([20261226, 5, seed, 0]))
    points = rng.uniform(-1.0, 1.0, (BATCHES * N, 3)) * [0.04, 0.045, np.pi]
    return points.astype("f4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run"))
    p.add_argument("--seed", type=int, default=POSE_SEED)
    args = p.parse_args()
    if not 0 <= args.seed <= 999999:
        p.error("seed must be in 0..999999")
    print(
        f"360° · {BATCHES * N} matched poses · seed {args.seed} · {GROUPS} × {N} = {GROUPS * N:,} episodes · 20 min max",
        flush=True,
    )
    if args.mode == "plan":
        return
    from .edge_study import run

    lock = getlock()
    if lock is None:
        raise RuntimeError("진행 중인 실험을 먼저 마치세요.")
    with lock:
        run(lock, full_turn_seed=args.seed)


if __name__ == "__main__":
    main()
