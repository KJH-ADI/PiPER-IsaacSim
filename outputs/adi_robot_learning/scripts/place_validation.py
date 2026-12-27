"""Audit the fixed study design, randomization, training records and recorded policies."""

import argparse
import json
import csv
import hashlib
import contextlib
import io

import torch
import numpy as np
from records import ROOT, RUNS, get, put
from runner import folder_for
from .audit import check
from .place_study import PLAN, design, study_hashes, verified
from .place_policy_check import require, checkpoint, policy_check, generate

FIELDS = (
    "grasp",
    "lift",
    "transport",
    "aligned",
    "lowered",
    "detached",
    "stable",
    "drop",
    "collision",
    "success",
)
META = ("seed", "condition", "run")
BOOK = RUNS / "studies/level3.json"
STUDY = ROOT / "research"
CONDS = ("fixed", "xy", "yaw", "xy_yaw")
ARMS = (
    "policy",
    "initial",
    "mask_xy",
    "mask_yaw",
    "mask_pose",
    "zero_transfer",
    "zero_release",
    "constant",
    "geometry",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def csv_write(path, items):
    if not items:
        raise ValueError("empty records")
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    temp.replace(path)


def branch(v):
    """Lexicographic selection check, independent of the training loop."""
    d = v["counts"]
    return (
        d["success"],
        -d["collision"],
        -d["drop"],
        d["transport"],
        d["lift"],
        -v["mean_landing_error_mm"],
    )


def meta(key):
    folder = folder_for(key)
    state = get(folder / "state.json")
    return dict(
        wall_seconds=round(state["end"] - state["start"], 3),
        total_peak_gpu_mib=state.get("peak_gpu_total_used_mib", 0),
    )


def outcome_check(key):
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled for evidence checks.")
    with contextlib.redirect_stdout(io.StringIO()):
        check(key)
    return policy_check(key)


def train_check(key, cfg, hashes, signature):
    require(verified(key, cfg, hashes) == signature, "stored checkpoint changed")
    folder = folder_for(key)
    result = get(folder / "result.json")
    train = rows(folder / "training.jsonl")
    metrics = rows(folder / "metrics.jsonl")
    vals = rows(folder / "validation.jsonl")
    n, k, mode, seed = cfg["envs"], cfg["iterations"], cfg["randomization"], cfg["seed"]
    require(
        len(train) == len(metrics) == k and checkpoint(folder / "last.pt")["step"] == k,
        "missing update",
    )
    points = [0] + [i for i in range(1, k + 1) if i % 5 == 0 or i == k]
    require(
        [v["checkpoint_iteration"] for v in vals[:-1]] == points,
        "development schedule changed",
    )
    selected = max(vals[:-1], key=branch)
    require(
        selected == result["selection"]
        and vals[-1]["checkpoint_iteration"]
        == selected["checkpoint_iteration"]
        == result["checkpoint_iteration"],
        "selection mismatch",
    )
    require(vals[-1]["counts"] == result["counts"], "selected re-run mismatch")
    require(
        result["seed"] == seed and result["randomization"] == mode,
        "training arm mismatch",
    )
    all_poses = []
    for expected_step, (batch, m) in enumerate(zip(train, metrics), 1):
        require(batch["iteration"] == m["iteration"] == expected_step, "step mismatch")
        x = np.asarray(batch["episodes"], dtype=np.float64)
        require(
            x.shape == (n, 19) and np.isfinite(x).all(),
            "bad training trajectory metadata",
        )
        expected = generate(n, "train", seed, expected_step, mode)
        require(np.array_equal(x[:, :3], expected), "wrong training reset")
        require((np.abs(x[:, 3:12]) <= 1).all(), "invalid action")
        require((x[:, -1] == 0).mean() == m["success_rate"], "training status mismatch")
        weighted = np.array(
            [4 * cfg["reach"], cfg["grasp"], cfg["lift"] * 0.5, 3, 1.5, 1.5]
        )
        require(
            np.isclose((x[:, 12:18] @ weighted).mean(), m["reward"], atol=3e-6),
            "reward mismatch",
        )
        all_poses.append(expected)
    activity = outcome_check(key)
    spawns = np.concatenate(all_poses)
    evidence = dict(
        seed=seed,
        condition=mode,
        run=key,
        steps=k,
        training_episodes=k * n,
        unique_training_poses=len(np.unique(spawns, axis=0)),
        development_episodes=n * len(vals),
        initial=vals[0]["successes"],
        selected_step=result["checkpoint_iteration"],
        selection_score=selected["successes"],
        selected_repeat=vals[-1]["successes"],
        final=vals[-2]["successes"],
        n=n,
        first_dev_90=next(
            (v["checkpoint_iteration"] for v in vals[:-1] if v["success_rate"] >= 0.9),
            None,
        ),
        exploratory_last=round(metrics[-1]["success_rate"] * n),
        exploratory_hits=round(sum(m["collision_rate"] for m in metrics) * n),
        exploratory_drop=round(sum(m["drop_rate"] for m in metrics) * n),
        training_seconds=round(result["training_seconds"], 3),
        **meta(key),
        torch_peak_mib=round(result["torch_peak_mib"], 3),
        ik_max_error_m=result["ik_max_error_m"],
        ik_min_margin_deg=result["ik_min_margin_deg"],
        actor_max_abs=max(activity["max_abs_action_error"].values()),
        api_cost=result["api_cost"],
        policy_sha256=signature,
    )
    curve = [
        dict(
            seed=seed,
            condition=mode,
            run=key,
            step=v["checkpoint_iteration"],
            training_trials=n * v["checkpoint_iteration"],
            dev_successes=v["successes"],
            dev_n=n,
            dev_collision=v["counts"]["collision"],
            dev_drop=v["counts"]["drop"],
            selected=int(v == selected),
            train_success_rate=None
            if not i
            else metrics[v["checkpoint_iteration"] - 1]["success_rate"],
        )
        for i, v in enumerate(vals[:-1])
    ]
    return evidence, curve, spawns, activity


def audit_training(book, partial=False, save=False):
    keys = study_hashes()
    require(book["files"] == keys and book["plan"] == PLAN, "frozen study changed")
    items = []
    curves = []
    poses = []
    actors = {}
    for tag, cfg in design():
        if tag not in book["models"] and partial:
            continue
        key = book["train"][tag]
        row, curve, array, activity = train_check(key, cfg, keys, book["models"][tag])
        print(
            f"{tag} {key} checked: {row['selected_repeat']}/{row['n']} selected step {row['selected_step']} | final {row['final']} | actor {row['actor_max_abs']:.2g}",
            flush=True,
        )
        items.append(row)
        curves.extend(curve)
        poses.append(array)
        actors[tag] = activity
    if save:
        require(
            not partial and len(items) == len(list(design())), "incomplete training"
        )
        csv_write(STUDY / "placement_training.csv", items)
        csv_write(STUDY / "placement_learning.csv", curves)
        put(
            STUDY / "placement_training_check.json",
            dict(models=book["models"], files=keys, measurements=actors),
        )
    return items, curves, poses, actors


def verified_test(book, partial=False):
    hashes = study_hashes()
    samples = []
    require(book["files"] == hashes and book["plan"] == PLAN, "frozen study changed")
    seen = set()
    for tag, train_cfg in design():
        key = book["test"].get(tag)
        if partial and (
            not key or get(folder_for(key) / "state.json")["status"] != "completed"
        ):
            continue
        source = book["train"][tag]
        require(
            verified(source, train_cfg, hashes) == book["models"][tag],
            "wrong source model",
        )
        full = train_cfg["randomization"] == "xy_yaw"
        cfg = dict(
            mode="evaluate",
            source=source,
            suite="all" if full else "policy",
            **PLAN["test"],
        )
        require(
            key and verified(key, cfg, hashes) == book["poses"], "different reset seed"
        )
        folder = folder_for(key)
        result = get(folder / "result.json")
        arm = ARMS if full else ("policy",)
        require(
            tuple(result["recorded_methods"]) == arm
            and tuple(result["diagnostics"]) == arm[1:],
            "missing control arms",
        )
        require(
            key not in seen and result["source"] == source, "duplicate or wrong source"
        )
        require(
            result["seed"] == PLAN["test"]["seed"]
            and result["model_seed"] == train_cfg["seed"],
            "wrong condition seed",
        )
        seen.add(key)
        activity = outcome_check(key)
        require(
            set(activity["max_abs_action_error"]) == set(arm), "audit missing actions"
        )
        samples.append(
            dict(
                key=key,
                source=source,
                tag=tag,
                cfg=train_cfg,
                result=result,
                activity=activity,
                paired=get(folder / "paired_trials.json"),
                cost=meta(key),
            )
        )
        print(
            f"{tag} {key} verified {len(arm)} arms × {result['episodes']} | actor {max(activity['max_abs_action_error'].values()):.2g}",
            flush=True,
        )
    return samples


def overlap(book, spawns, dev=False):
    cfg = PLAN["test"]
    require(
        len(book["models"]) == len(list(design())) and book["poses"],
        "test not released",
    )
    test = generate(cfg["envs"] * cfg["batches"], "test", cfg["seed"])
    require(
        hashlib.sha256(test.tobytes()).hexdigest() == book["poses"],
        "test pose signature mismatch",
    )
    full = {tuple(x) for x in test.tolist()}
    require(len(full) == len(test), "duplicate test pose")
    other = (
        generate(PLAN["train"]["envs"], "development")
        if dev
        else np.concatenate(spawns)
    )
    return len(full.intersection(map(tuple, other.tolist())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Only check completed records; do not save",
    )
    p.add_argument(
        "--test", action="store_true", help="Also verify test runs, when available"
    )
    p.add_argument(
        "--save",
        action="store_true",
        help="Write confirmed training metrics to research/",
    )
    args = p.parse_args()
    if args.partial and args.save:
        p.error("Cannot save partial results")
    torch.set_num_threads(1)
    book = get(BOOK)
    train, _, spawns, _ = audit_training(book, args.partial, args.save)
    print(len(train), "models checked")
    if args.test:
        verified_test(book, args.partial)
        print(
            "exact overlap with test",
            overlap(book, spawns),
            overlap(book, spawns, True),
        )


if __name__ == "__main__":
    main()
