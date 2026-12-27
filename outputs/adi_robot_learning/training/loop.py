"""Separate training, fixed development checks, and new-seed checkpoint rollout."""

import csv, shutil, time
import numpy as np
import torch
from records import RUNS, put, append
from autorl.search import candidate, proposal_input
from .ppo import Agent
from .lift import OBS

KEYS = ("reach", "grasp", "lift", "lr")
CODES = ("success", "drop", "no_hold", "drift", "low_or_unstable")


def summarize(env):
    s = env.stats
    codes = torch.bincount(s["code"], minlength=len(CODES)).cpu().tolist()
    return dict(
        episodes=env.num_envs,
        successes=codes[0],
        success_rate=codes[0] / env.num_envs,
        drop_rate=codes[1] / env.num_envs,
        failures=dict(zip(CODES[1:], codes[1:])),
        mean_height_mm=float(s["height"].mean()) * 1000,
        rewards=dict(zip(KEYS[:3], (float(r.mean()) for r in env.phase_rewards[:3]))),
        mean_bilateral_fraction=float(s["contact_fraction"].mean()),
    )


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def checkpoint(path, env, agent, opt):
    data = torch.load(path, map_location=env.device, weights_only=True)
    if data["schema"] != "piper-lift-v1":
        raise ValueError("incompatible checkpoint")
    agent.load_state_dict(data["agent"])
    if opt is not None:
        opt.load_state_dict(data["optimizer"])
    return data


def evaluate(agent, env, offsets, folder, label):
    data, rewards = agent.collect(env, offsets, True, True)
    result = summarize(env)
    result["split"] = label
    result["duration_s"] = env.step_dt * 4
    result["evaluation"] = "bilateral-lift-v2"
    trace = torch.stack(env.trace).cpu().numpy()
    np.savez_compressed(
        folder / "replay.npz",
        states=trace,
        offset_m=offsets.cpu().numpy(),
        actions=torch.stack([d[1].tanh() for d in data]).cpu().numpy(),
        force_n=torch.stack(env.loads).cpu().numpy(),
        hz=120,
        force_indices=np.arange(144, 193, 6),
    )
    trials = []
    for i in range(env.num_envs):
        row = {k: v[i].item() for k, v in env.stats.items()}
        row.update(
            index=i, offset_mm=float(offsets[i]) * 1000, outcome=CODES[row["code"]]
        )
        trials.append(row)
    put(folder / "episodes.json", trials)
    return result


def log_batch(env, folder, trial, it, values, actions):
    numeric = (
        torch.stack(
            [
                env.offsets,
                *[d[1].tanh() for d in actions],
                *values,
                env.stats["code"],
                env.stats["height"],
                env.stats["contact_fraction"],
            ],
            dim=1,
        )
        .cpu()
        .tolist()
    )
    append(
        folder / "training.jsonl",
        dict(
            round=trial,
            iteration=it,
            columns=[
                "offset_m",
                "alignment",
                "closure",
                "rise",
                "r_reach",
                "r_grasp",
                "r_lift",
                "r_hold",
                "code",
                "height_m",
                "contact_fraction",
            ],
            episodes=numeric,
        ),
    )


def metric(folder, row):
    path = folder / "metrics.csv"
    header = not path.exists()
    with path.open("a", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(row))
        if header:
            w.writeheader()
        w.writerow(row)
    append(folder / "metrics.jsonl", row)
    print("PPO", row, flush=True)


def execute(env, c, folder):
    start = time.monotonic()
    n = env.num_envs
    seed = c["seed"]
    mode = c["mode"]
    span = c.get("span_mm", 12) / 1000.0
    dev = torch.linspace(-span * 5 / 6, span * 5 / 6, n, device=env.device)
    if mode == "evaluate":
        agent = Agent(OBS).to(env.device)
        state = checkpoint(RUNS / c["source"] / "best.pt", env, agent, None)
        env.weights = tuple(state["params"][k] for k in KEYS[:3])
        generator = torch.Generator(device=env.device).manual_seed(2_000_000 + seed)
        offsets = (
            torch.rand(n, device=env.device, generator=generator) * 2 - 1
        ) * 0.012
        result = evaluate(agent, env, offsets, folder, "probe")
        # Matched-placement diagnostic, never used for checkpoint selection.
        probes = {}
        details = {}

        def record_codes(name, placement):
            details[name] = {
                "offset_m": placement.cpu().tolist(),
                "codes": env.stats["code"].cpu().tolist(),
            }

        record_codes("probe", offsets)
        for label, positions in [
            ("probe", offsets),
            ("wide", torch.linspace(-0.022, 0.022, n, device=env.device)),
            ("stress", torch.linspace(-0.032, 0.032, n, device=env.device)),
        ]:
            if (folder / "STOP").exists():
                return dict(stopped=True)
            if label != "probe":
                agent.collect(env, positions, True)
                probes[label] = summarize(env)
                record_codes(label, positions)
            agent.collect(env, positions, True, mask_y=True)
            probes[label + "_masked_y"] = summarize(env)
            record_codes(label + "_masked_y", positions)
            env.offsets = positions
            env.reset()
            for cmd in (0.0, 0.69, 0.95, 0.0):
                env.step(torch.full_like(positions, cmd)[:, None])
            probes[label + "_constant"] = summarize(env)
            record_codes(label + "_constant", positions)
        if len(details) != 9 or set(probes) != set(details) - {"probe"}:
            raise RuntimeError("incomplete matched placements")
        put(folder / "paired_trials.json", details)
        put(folder / "diagnostics.json", probes)
        result.update(
            diagnostics=probes,
            source=c["source"],
            params=state["params"],
            checkpoint_iteration=state["step"],
        )
        return result
    rounds = c["rounds"] if mode == "autorl" else 1
    winner = None
    completed = []
    history = []
    plateau = 0
    for trial in range(1, rounds + 1):
        if (folder / "STOP").exists():
            return dict(stopped=True, finished_rounds=completed)
        context = None
        if trial > 1:
            context = proposal_input(c, winner, history)
            put(folder / f"proposal_{trial}_input.json", context)
        cfg = candidate(c, context, trial)
        if trial > 1:
            patch = {k: cfg[k] for k in KEYS if cfg[k] != winner["params"][k]}
            put(folder / f"proposal_{trial}_patch.json", patch)
        if trial > 1 and any(
            all(cfg[k] == v["params"][k] for k in KEYS) for v in completed
        ):
            break
        params = {k: cfg[k] for k in KEYS}
        torch.manual_seed(seed)
        agent = Agent(OBS).to(env.device)
        opt = torch.optim.Adam(agent.parameters(), lr=params["lr"])
        base = 0
        if mode == "resume":
            prev = checkpoint(RUNS / c["source"] / "last.pt", env, agent, opt)
            base = prev["step"]
            params = prev["params"]
        env.weights = tuple(params[k] for k in KEYS[:3])
        trialdir = folder / f"round_{trial}"
        trialdir.mkdir()
        put(trialdir / "params.json", params)
        agent.collect(env, dev, True)
        before = summarize(env)
        put(trialdir / "baseline.json", before)
        print("BASELINE", before, flush=True)
        best = (before["success_rate"], -before["drop_rate"])
        initial = dict(
            schema="piper-lift-v1",
            step=base,
            params=params,
            agent=agent.state_dict(),
            optimizer=opt.state_dict(),
        )
        save(trialdir / "best.pt", initial)
        if mode == "resume":
            source = RUNS / c["source"]
            put(
                folder / "resume.json",
                dict(
                    source=c["source"],
                    step=base,
                    params=params,
                    source_round=prev.get("round", 1),
                ),
            )
            if (source / "best.pt").is_file():
                prior = checkpoint(source / "best.pt", env, agent, None)
                if prior["params"] == params:
                    agent.collect(env, dev, True)
                    v = summarize(env)
                    score = (v["success_rate"], -v["drop_rate"])
                    if score >= best:
                        best = score
                        save(trialdir / "best.pt", prior)
                checkpoint(source / "last.pt", env, agent, opt)
        if base > 0:
            shutil.copyfile(trialdir / "best.pt", folder / "best.pt")
        for it in range(1, c["iterations"] + 1):
            if (folder / "STOP").exists():
                return dict(stopped=True, finished_rounds=completed, step=base + it - 1)
            step = base + it
            torch.manual_seed(seed * 100003 + step)
            offsets = (torch.rand(n, device=env.device) * 2 - 1) * span
            data, r = agent.collect(env, offsets)
            stats = summarize(env)
            log_batch(env, folder, trial, step, r, data)
            kl = agent.update(opt, data, r)
            row = dict(
                round=trial,
                iteration=step,
                reward=float(r.sum(0).mean()),
                success_rate=stats["success_rate"],
                drop_rate=stats["drop_rate"],
                reach=float(r[0].mean()),
                grasp=float(r[1].mean()),
                lift=float(r[2:].sum(0).mean()),
                kl=kl,
                elapsed_s=round(time.monotonic() - start, 3),
            )
            metric(folder, row)
            history.append(row)
            model = dict(
                schema="piper-lift-v1",
                step=step,
                round=trial,
                params=params,
                agent=agent.state_dict(),
                optimizer=opt.state_dict(),
            )
            save(folder / "last.pt", model)
            put(folder / "last_meta.json", dict(step=step, round=trial, params=params))
            if it % 5 == 0 or it == c["iterations"] or it == 1:
                agent.collect(env, dev, True)
                val = summarize(env)
                score = (val["success_rate"], -val["drop_rate"])
                append(
                    folder / "validation.jsonl",
                    dict(round=trial, iteration=step, **val),
                )
                if score > best or (score == best and it == 1 and base == 0):
                    best = score
                    save(trialdir / "best.pt", model)
                    if trial == 1:
                        save(folder / "best.pt", model)
            put(
                folder / "progress.json",
                dict(
                    phase=f"PPO · {trial}/{rounds}",
                    iteration=(trial - 1) * c["iterations"] + it,
                    total=c["iterations"] * rounds,
                    round=trial,
                ),
            )
        chosen = checkpoint(trialdir / "best.pt", env, agent, None)
        feedback = evaluate(agent, env, dev, trialdir, "development")
        feedback.update(
            params=params,
            best_round=trial,
            checkpoint_iteration=chosen["step"],
            initial_rate=before["success_rate"],
            span_mm=span * 1000,
            dev_span_mm=span * 1000 * 5 / 6,
            iterations=c["iterations"],
            seed=seed,
        )
        put(trialdir / "result.json", feedback)
        completed.append(feedback)
        append(folder / "comparison.jsonl", feedback)
        if winner is None or (feedback["success_rate"], -feedback["drop_rate"]) > (
            winner["success_rate"],
            -winner["drop_rate"],
        ):
            winner = feedback
            for name in ("best.pt", "episodes.json", "replay.npz"):
                shutil.copyfile(trialdir / name, folder / name)
            plateau = 0
        else:
            plateau += 1
        if plateau >= 2:
            break
    return dict(
        **winner,
        candidates=completed,
        training_episodes=n * c["iterations"] * len(completed),
        training_seconds=time.monotonic() - start,
        torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        provider="local-rules" if rounds > 1 else "human",
        api_cost=0,
    )
