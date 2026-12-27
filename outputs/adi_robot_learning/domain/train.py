"""On-policy training. Development lanes never contribute gradients."""

import math
import time
import torch
import numpy as np
from training.loop import save, metric
from training.waypoint_ppo import LABELS
from records import put, append
from runner import folder_for
from scripts.place_study import digest
from .cases import VERSION, training_data
from .policy import Agent, rollout, feedback, SCHEMA
from .record import summarize, capture


def load(file, actor, device, opt=None):
    d = torch.load(file, map_location=device, weights_only=True)
    if d["schema"] != SCHEMA or d["evaluation"] != VERSION:
        raise ValueError("wrong policy version")
    actor.load_state_dict(d["agent"])
    if opt is not None:
        opt.load_state_dict(d["optimizer"])
    return d


def score(stat):
    counts = stat["counts"]
    return (
        stat["successes"],
        -counts["collision"],
        -counts["drop"],
        counts["transport"],
        counts["lift"],
        -stat["mean_landing_error_mm"],
    )


def run(env, folder, c):
    start = time.monotonic()
    seed, n = c["seed"], c["envs"]
    train_n = 3 * n // 4
    dev = slice(train_n, None)
    torch.manual_seed(seed)
    agent = Agent().to(env.device)
    opt = torch.optim.Adam(agent.parameters(), lr=c["lr"])
    base = 0

    def state(step):
        return dict(
            schema=SCHEMA,
            evaluation=VERSION,
            step=step,
            seed=seed,
            profile=c["profile"],
            variant=c["variant"],
            envs=n,
            lr=c["lr"],
            agent=agent.state_dict(),
            optimizer=opt.state_dict(),
        )

    def validate(step):
        # Validation owns the final quarter of the lanes. Do not restore retired
        # training materials into the other lanes when running this check.
        rollout(env, env.trials, "ppo", agent)
        stats = summarize(env, dev) | dict(checkpoint_iteration=step)
        append(folder / "validation.jsonl", stats)
        print("DEV", step, stats["counts"], round(stats["mean_landing_error_mm"], 3))
        return stats

    def stopped(step):
        return dict(
            task="domain",
            split="development",
            evaluation=VERSION,
            stopped=True,
            step=step,
            training_episodes=(step - base) * train_n,
        )

    if c["action"] == "resume":
        source = folder_for(c["source"])
        if digest(source / "last.pt") != c["source_sha256"]:
            raise RuntimeError("resume file changed")
        record = load(source / "last.pt", agent, env.device, opt)
        if any(record[k] != c[k] for k in ("seed", "envs", "lr", "profile")):
            raise ValueError("resume parameters changed")
        base = record["step"]
        put(folder / "resume.json", dict(source=c["source"], step=base))
    else:
        save(folder / "initial.pt", state(0))
    initial = best = validate(base)
    put(folder / "baseline.json", initial)
    save(folder / "best.pt", state(base))
    save(folder / "last.pt", state(base))
    if base and (source / "best.pt").is_file():
        prev = load(source / "best.pt", agent, env.device)
        other = validate(prev["step"])
        if score(other) >= score(best):
            best = other
            save(folder / "best.pt", prev)
        load(source / "last.pt", agent, env.device, opt)
    for local in range(1, c["iterations"] + 1):
        step = base + local
        if (folder / "STOP").exists():
            return stopped(step - 1)
        torch.manual_seed(seed * 100003 + step)
        agent.noise = max(0.045, math.exp(-max(0, step - 10) / 14))
        for group in opt.param_groups:
            group["lr"] = c["lr"] * agent.noise
        trials = training_data(n, seed, step, c["profile"], c["variant"])
        batch = rollout(env, trials, "ppo", agent, train=True)
        idx = slice(0, train_n)
        rewards, mask = [v[:, idx] for v in feedback(env)]
        kl = agent.update(opt, batch, rewards, mask)
        stats = summarize(env, idx)
        cp = stats["counts"]
        metric(
            folder,
            dict(
                round=1,
                iteration=step,
                reward=float(rewards.sum(0).mean()),
                **{key + "_rate": val / train_n for key, val in cp.items()},
                **dict(zip(LABELS, rewards.mean(1).cpu().tolist())),
                kl=kl,
                noise=agent.noise,
                effective_lr=opt.param_groups[0]["lr"],
                elapsed_s=round(time.monotonic() - start, 3),
            ),
        )
        np.savez_compressed(
            folder / f"train_{step:04d}.npz",
            cases=trials[idx],
            readback=env.observed[idx],
            actions=env.actions[idx].cpu().numpy(),
            rewards=rewards.cpu().numpy(),
            mask=mask.cpu().numpy(),
            code=env.stats["code"][idx].cpu().numpy(),
            abort_tick=env.abort_tick[idx].cpu().numpy(),
        )
        save(folder / "last.pt", state(step))
        put(folder / "last_meta.json", dict(step=step, round=1))
        if (folder / "STOP").exists():
            return stopped(step)
        if step % 5 == 0 or local == c["iterations"]:
            valid = validate(step)
            if score(valid) > score(best):
                best = valid
                save(folder / "best.pt", state(step))
        put(
            folder / "progress.json",
            dict(
                phase="PPO · 크기와 물성",
                iteration=local,
                total=c["iterations"],
                best=best["successes"],
                dev_episodes=n - train_n,
            ),
        )
    saved = load(folder / "best.pt", agent, env.device)
    final = validate(saved["step"])
    groups = [
        capture(
            env,
            folder,
            "stage_000",
            dev,
            method="ppo" if c["variant"] == "mixed" else "nominal",
            guard=True,
            fault="none",
            source=folder.name,
            sha256=digest(folder / "best.pt"),
            seed=seed,
            batch=0,
        )
    ]
    return dict(
        **final,
        task="domain",
        evaluation=VERSION,
        split="development",
        seed=seed,
        initial_rate=initial["success_rate"],
        base=base,
        policy_sha256=digest(folder / "best.pt"),
        training_episodes=c["iterations"] * train_n,
        total_training_episodes=(base + c["iterations"]) * train_n,
        training_seconds=time.monotonic() - start,
        torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        selection=best,
        groups=groups,
    )
