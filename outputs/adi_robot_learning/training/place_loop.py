"""Training and evidence collection for the randomized Isaac Lab tray task."""

import time
import math
import torch
import numpy as np
from evaluation.placement import VERSION, PREVIOUS, ORIGINAL, CODES, HZ, LENGTH, PHASES
from records import RUNS, put, append
from .loop import save, metric
from .waypoint_ppo import PlaceAgent, positions, ACTION_KEYS, SCHEMA, LABELS

EVENTS = (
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


def summary(env, raw):
    s = env.stats
    counts = torch.bincount(s["code"], minlength=len(CODES)).cpu().tolist()
    rates = {k + "_rate": float(s[k].float().mean()) for k in EVENTS}
    return dict(
        episodes=env.num_envs,
        successes=counts[0],
        **rates,
        counts={k: int(s[k].sum()) for k in EVENTS},
        failures=dict(zip(CODES[1:], counts[1:])),
        mean_lift_mm=float(s["lift_height_mm"].mean()),
        mean_landing_error_mm=float(s["landing_error_mm"].mean()),
        rewards=dict(zip(LABELS, raw.mean(1).cpu().tolist())),
        duration_s=LENGTH / HZ,
        evaluation=env.version,
        task="place",
    )


def rows(env, spawns, actions):
    metrics = {k: v.cpu().tolist() for k, v in env.stats.items()}
    actions = actions.cpu().numpy()
    points = env.trace[0, :, 8:10].cpu().numpy()
    return [
        {
            **{k: v[i] for k, v in metrics.items()},
            "index": i,
            "x_m": float(points[i, 0]),
            "y_m": float(points[i, 1]),
            "yaw_deg": float(np.rad2deg(spawns[i, 2])),
            "outcome": CODES[metrics["code"][i]],
            "actions": dict(zip(ACTION_KEYS, actions[i].tolist())),
        }
        for i in range(env.num_envs)
    ]


def trace(env, spawns, actions, folder):
    np.savez_compressed(
        folder / "replay.npz",
        states=env.trace.cpu().numpy(),
        force_n=env.loads.cpu().numpy(),
        velocity=env.velocity.cpu().numpy(),
        spawns=spawns,
        actions=actions.cpu().numpy(),
        hz=HZ,
        task="place",
        version=env.version,
    )
    put(folder / "episodes.json", rows(env, spawns, actions))


def score(info):
    return (
        info["successes"],
        -info["counts"]["collision"],
        -info["counts"]["drop"],
        info["counts"]["transport"],
        info["counts"]["lift"],
        -info["mean_landing_error_mm"],
    )


def load(file, agent, device, opt=None):
    d = torch.load(file, map_location=device, weights_only=True)
    if d["schema"] != SCHEMA or d["evaluation"] not in (VERSION, PREVIOUS, ORIGINAL):
        raise ValueError("incompatible tray policy")
    agent.load_state_dict(d["agent"])
    if opt is not None:
        opt.load_state_dict(d["optimizer"])
    return d


def train(env, c, folder, agent, start):
    seed = c["seed"]
    n = env.num_envs
    variation = c["randomization"]
    dev = positions(n, "development")
    opt = torch.optim.Adam(agent.parameters(), lr=c["lr"])
    base = 0
    if c["mode"] == "resume":
        src = RUNS / c["source"]
        record = load(src / "last.pt", agent, env.device, opt)
        if record["evaluation"] != env.version:
            raise ValueError("resume version mismatch")
        base = record["step"]
        put(
            folder / "resume.json",
            dict(
                source=c["source"],
                step=base,
                randomization=variation,
                params=record["params"],
            ),
        )
    params = {k: c[k] for k in ("reach", "grasp", "lift", "lr")}

    def state(step):
        return dict(
            schema=SCHEMA,
            evaluation=env.version,
            step=step,
            randomization=variation,
            seed=seed,
            params=params,
            agent=agent.state_dict(),
            optimizer=opt.state_dict(),
        )

    def validate(step):
        _, actions, raw, _ = agent.rollout(env, c, dev)
        val = summary(env, raw)
        val["checkpoint_iteration"] = step
        append(folder / "validation.jsonl", val)
        print(
            "DEV",
            step,
            val["counts"],
            round(val["mean_landing_error_mm"], 2),
            flush=True,
        )
        return val, actions

    best, act = validate(base)
    initial = best["success_rate"]
    save(folder / "best.pt", state(base))
    put(folder / "baseline.json", best)
    if base:
        if (src / "best.pt").is_file():
            previous = load(src / "best.pt", agent, env.device, opt)
            other, act = validate(previous["step"])
            if score(other) >= score(best):
                best = other
                save(folder / "best.pt", previous)
            load(src / "last.pt", agent, env.device, opt)
    for local in range(1, c["iterations"] + 1):
        if (folder / "STOP").exists():
            return dict(stopped=True, step=base + local - 1, task="place")
        step = base + local
        torch.manual_seed(seed * 100003 + step)
        if env.version != ORIGINAL:
            agent.noise = max(0.06, math.exp(-max(0, step - 6) / 10))
            for group in opt.param_groups:
                group["lr"] = c["lr"] * agent.noise
        spawns = positions(n, "train", seed, step, variation)
        batch, actions, raw, rewards = agent.rollout(env, c, spawns, train=True)
        stats = summary(env, raw)
        kl = agent.update(opt, batch, rewards)
        data = (
            torch.cat([env.spawns, actions, raw.T, env.stats["code"][:, None]], dim=1)
            .cpu()
            .tolist()
        )
        append(
            folder / "training.jsonl",
            dict(
                round=1,
                iteration=step,
                columns=[
                    "dx_m",
                    "dy_m",
                    "yaw_rad",
                    *ACTION_KEYS,
                    *["raw_" + k for k in LABELS],
                    "code",
                ],
                episodes=data,
            ),
        )
        metric(
            folder,
            dict(
                round=1,
                iteration=step,
                reward=float(rewards.sum(0).mean()),
                **{
                    k + "_rate": stats[k + "_rate"]
                    for k in (
                        "success",
                        "grasp",
                        "lift",
                        "transport",
                        "drop",
                        "collision",
                    )
                },
                **dict(zip(LABELS, rewards.mean(1).cpu().tolist())),
                kl=kl,
                noise=agent.noise,
                effective_lr=opt.param_groups[0]["lr"],
                elapsed_s=round(time.monotonic() - start, 2),
            ),
        )
        save(folder / "last.pt", state(step))
        put(folder / "last_meta.json", dict(step=step, round=1, params=params))
        if step % 5 == 0 or local == c["iterations"]:
            info, act = validate(step)
            if score(info) > score(best):
                best = info
                save(folder / "best.pt", state(step))
        put(
            folder / "progress.json",
            dict(phase="PPO · 트레이 이송", iteration=local, total=c["iterations"]),
        )
    chosen = load(folder / "best.pt", agent, env.device)
    final, act = validate(chosen["step"])
    trace(env, dev, act, folder)
    return dict(
        **final,
        split="development",
        selection=best,
        initial_rate=initial,
        params=params,
        seed=seed,
        training_episodes=n * c["iterations"],
        training_seconds=time.monotonic() - start,
        torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        params_schema=SCHEMA,
        iterations=c["iterations"],
        randomization=variation,
        api_cost=0,
    )


def execute(env, c, folder):
    start = time.monotonic()
    torch.manual_seed(c["seed"])
    agent = PlaceAgent().to(env.device)
    if c["mode"] == "evaluate":
        from .place_evaluation import evaluate

        result = evaluate(env, c, folder, agent)
    else:
        result = train(env, c, folder, agent, start)
    result.update(
        ik_max_error_m=env.solver.max_error,
        ik_min_margin_deg=float(np.rad2deg(env.solver.min_margin)),
        phases=list(PHASES),
    )
    return result
