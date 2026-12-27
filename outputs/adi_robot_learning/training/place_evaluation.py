"""Paired held-out inference with the selected state policy. Never changes a model."""

from collections import Counter
import csv
import hashlib
import time

import numpy as np
import torch
from records import RUNS, put, append
from evaluation.placement import CODES, HZ, LENGTH, VERSION
from .place_loop import EVENTS, load, rows
from .waypoint_ppo import PlaceAgent, positions, METHODS, LABELS, ACTION_KEYS


def summarize(records, rewards, version=VERSION):
    n = len(records)
    count = {k: sum(int(r[k]) for r in records) for k in EVENTS}
    rates = {k + "_rate": v / n for k, v in count.items()}
    fail = Counter(r["outcome"] for r in records)
    distances = [r["landing_error_mm"] for r in records if r["success"]]
    return dict(
        task="place",
        episodes=n,
        successes=count["success"],
        counts=count,
        **rates,
        failures={k: fail[k] for k in CODES[1:]},
        mean_lift_mm=float(np.mean([r["lift_height_mm"] for r in records])),
        mean_landing_error_mm=float(np.mean([r["landing_error_mm"] for r in records])),
        success_landing_mm=float(np.mean(distances)) if distances else None,
        rewards=dict(zip(LABELS, np.mean(rewards, axis=0).tolist())),
        duration_s=LENGTH / HZ,
        evaluation=version,
    )


def evaluate(env, c, folder, agent):
    path = RUNS / c["source"] / "best.pt"
    state = load(path, agent, env.device)
    if state["evaluation"] != env.version:
        raise ValueError("score version mismatch")
    torch.manual_seed(state["seed"])
    initial = PlaceAgent().to(env.device)
    n = env.num_envs
    split = c.get("split", "probe")
    batches = c.get("batches", 1)
    methods = METHODS if c.get("suite", "all") == "all" else ("policy",)
    cases = positions(n * batches, split, c["seed"])
    details = {}
    paired = {
        "spawns": cases.tolist(),
        "columns": ["dx_m", "dy_m", "yaw_rad"],
        "arms": {},
    }
    start = time.monotonic()
    for j, m in enumerate(methods):
        saved = {name: [] for name in ("states", "velocity", "force_n", "actions")}
        controller = initial if m == "initial" else agent
        trials = []
        scores = []
        for b in range(batches):
            if (folder / "STOP").exists():
                return dict(stopped=True)
            put(
                folder / "progress.json",
                dict(
                    phase=f"트레이 평가 · {m} {b + 1}/{batches}",
                    iteration=j * batches + b,
                    total=len(methods) * batches,
                ),
            )
            spawns = cases[b * n : (b + 1) * n]
            _, actions, raw, _ = controller.rollout(env, c, spawns, method=m)
            chunk = rows(env, spawns, actions)
            for row in chunk:
                row["index"] += b * n
            trials.extend(chunk)
            scores.extend(raw.T.cpu().tolist())
            if m == "policy" or split == "test":
                for key, tensor in (
                    ("states", env.trace),
                    ("velocity", env.velocity),
                    ("force_n", env.loads),
                    ("actions", actions),
                ):
                    saved[key].append(tensor.cpu().numpy().copy())
        arm = summarize(trials, scores, env.version)
        details[m] = arm
        paired["arms"][m] = {k: [r[k] for r in trials] for k in ("code", *EVENTS)}
        print("PAIRED", m, arm["counts"], flush=True)
        append(folder / "comparison.jsonl", dict(method=m, **arm))
        if m == "policy":
            put(folder / "episodes.json", trials)
            with (folder / "episodes.csv").open("w", newline="") as f:
                wr = csv.DictWriter(
                    f,
                    fieldnames=[k for k in trials[0] if k != "actions"]
                    + list(ACTION_KEYS),
                )
                wr.writeheader()
                for row in trials:
                    wr.writerow(
                        {k: v for k, v in row.items() if k != "actions"}
                        | row["actions"]
                    )
        else:
            put(folder / (m + ".json"), trials)
        if saved["states"]:
            filename = "replay.npz" if m == "policy" else f"trace_{m}.npz"
            np.savez_compressed(
                folder / filename,
                **{
                    key: np.concatenate(parts, axis=0 if key == "actions" else 1)
                    for key, parts in saved.items()
                },
                spawns=cases,
                hz=HZ,
                task="place",
                version=env.version,
            )
            saved.clear()
        put(folder / "paired_trials.json", paired)
    primary = details.pop("policy")
    put(folder / "diagnostics.json", details)
    return dict(
        **primary,
        diagnostics=details,
        source=c["source"],
        checkpoint_iteration=state["step"],
        randomization=state["randomization"],
        model_seed=state["seed"],
        params=state["params"],
        split=split,
        seed=c["seed"],
        batches=batches,
        recorded_methods=list(methods) if split == "test" else ["policy"],
        seconds=time.monotonic() - start,
        policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        poses_sha256=hashlib.sha256(cases.tobytes()).hexdigest(),
        replay_index=c.get("replay_index", 0),
    )
