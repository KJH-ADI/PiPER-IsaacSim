"""Inference only. Keep the sampled cube quaternion and every post-approach observation intact."""

import numpy as np
import torch
from evaluation.placement import PHASES, HZ
from records import get, put, append
from runner import folder_for
from training.waypoint_ppo import (
    DECISIONS,
    SIZES,
    PlaceAgent,
    RANGE,
    reference,
    signals,
)
from .turn_study import blocks, stem, poses, N
from .place_study import digest


def first_input(x, raw=False):
    obs = x.clone()
    if not raw:
        # x[:, 2] carries a measured yaw divided by 40 degrees.
        obs[:, 2] = (torch.remainder(40 * obs[:, 2] + 45, 90) - 45) / 40
    return obs


@torch.no_grad()
def run_group(env, actor, cfg, spawns, label):
    env.spawns = torch.as_tensor(spawns, dtype=torch.float32, device=env.device)
    x = env.reset()[0]["policy"]
    if (
        not torch.isfinite(x).all()
        or (x[:, :3] * x.new_tensor(RANGE) - env.spawns).abs().max() > 0.0001
    ):
        raise RuntimeError("full-turn reset mismatch")
    x = first_input(x, label == "raw")
    first = x[:, :3].clone()
    actions = []
    for i in range(len(PHASES)):
        a = x.new_zeros((env.num_envs, 3))
        if i in DECISIONS:
            j = len(actions)
            chosen = (
                reference(i, x) if label == "geometry" else actor.dist(j, x).mean.tanh()
            )
            a[:, : SIZES[j]] = chosen
            actions.append(chosen)
        obs, _, term, trunc, _ = env.step(a)
        x = obs["policy"]
    raw, rewards = signals(env, cfg)
    if (
        not term.all()
        or trunc.any()
        or not all(
            torch.isfinite(v).all()
            for v in (env.trace, env.loads, env.velocity, rewards)
        )
    ):
        raise RuntimeError("invalid full-turn rollout")
    return first, torch.cat(actions, 1), raw


def execute(env, folder, book):
    from training.place_loop import load, rows, summary

    cfg = get(folder / "config.json")
    schedule = list(blocks())
    spawns = poses(cfg["seed"])
    if len(schedule) != cfg["iterations"] or env.num_envs != N:
        raise ValueError("different turn protocol")
    actor = PlaceAgent().to(env.device).eval()
    groups = []
    for i, (batch, label, seed, tag) in enumerate(schedule):
        if (folder / "STOP").exists():
            return
        put(
            folder / "progress.json",
            dict(
                phase=f"360° 회전 · {batch + 1}/3 · {label} · {seed or '기하'}",
                iteration=i,
                total=len(schedule),
            ),
        )
        key = book["train"][tag] if tag else ""
        if tag:
            path = folder_for(key) / "best.pt"
            if digest(path) != book["models"][tag]:
                raise ValueError("checkpoint changed")
            state = load(path, actor, env.device)
            if (
                f"{state['seed']}-{state['randomization']}" != tag
                or state["evaluation"] != env.version
            ):
                raise ValueError("unexpected model")
        starts = spawns[batch * N : (batch + 1) * N]
        first, commands, raw = run_group(env, actor, cfg, starts, label)
        trials = rows(env, starts, commands)
        name = stem(batch, label, seed)
        np.savez_compressed(
            folder / (name + ".npz"),
            spawns=starts,
            initial_input=first.cpu().numpy(),
            actions=commands.cpu().numpy(),
            states=env.trace.cpu().numpy(),
            velocity=env.velocity.cpu().numpy(),
            force_n=env.loads.cpu().numpy(),
            hz=HZ,
        )
        put(folder / (name + ".json"), trials)
        item = dict(
            batch=batch, label=label, seed=seed, source=key, **summary(env, raw)
        )
        groups.append(item)
        append(folder / "comparison.jsonl", item)
        print(name, item["counts"], flush=True)
    put(
        folder / "result.json",
        dict(task="place", split="turn", evaluation=env.version, turn_groups=groups),
    )
