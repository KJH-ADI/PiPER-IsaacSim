"""Run once after the main study, under scripts.edge_study's resource lock."""

import sys
import traceback
from records import get, put, append, ROOT


def execute(env, folder, book):
    import torch
    import numpy as np
    from runner import folder_for
    from .edge_cases import poses, cells, perturbation, stem, agent_type
    from training.place_loop import load, rows, summary
    from .place_study import digest

    spawns = poses()
    config = get(folder / "config.json")
    actor = agent_type()().to(env.device).eval()
    table = []
    schedule = list(cells())
    for i, (label, seed, tag) in enumerate(schedule):
        if (folder / "STOP").exists():
            return
        put(
            folder / "progress.json",
            dict(
                phase=f"가장자리 검증 · {label} · {seed or '기하'}",
                iteration=i,
                total=len(schedule),
            ),
        )
        key = book["train"][tag] if tag else ""
        method = "policy" if tag else "geometry"
        if tag:
            path = folder_for(key) / "best.pt"
            if digest(path) != book["models"][tag]:
                raise ValueError("checkpoint changed")
            state = load(path, actor, env.device)
            if (
                f"{state['seed']}-{state['randomization']}" != tag
                or state["evaluation"] != env.version
            ):
                raise ValueError("model condition differs")
        offset = perturbation(label)
        actor.offset = torch.from_numpy(offset).to(env.device)
        _, actions, raw, _ = actor.rollout(env, config, spawns, method=method)
        trials = rows(env, spawns, actions)
        filename = stem(label, seed)
        np.savez_compressed(
            folder / (filename + ".npz"),
            states=env.trace.cpu().numpy(),
            velocity=env.velocity.cpu().numpy(),
            force_n=env.loads.cpu().numpy(),
            actions=actions.cpu().numpy(),
            spawns=spawns,
            offset=offset,
            hz=120,
        )
        put(folder / (filename + ".json"), trials)
        item = dict(label=label, seed=seed, source=key, **summary(env, raw))
        table.append(item)
        append(folder / "comparison.jsonl", item)
        print(filename, item["counts"], flush=True)
    put(
        folder / "result.json",
        dict(
            task="place",
            split="edge",
            evaluation=env.version,
            edge_groups=table,
        ),
    )


def main():
    from runner import folder_for, active

    key = sys.argv[1]
    if active() != key:
        raise SystemExit("use scripts.edge_study run")
    sys.argv = sys.argv[:1]
    folder = folder_for(key)
    info = get(folder / "state.json")
    if (
        not (info.get("edge_probe") or info.get("turn_probe"))
        or (folder / "result.json").exists()
    ):
        raise SystemExit("requires a fresh supervised probe")
    book = get(folder / "manifest.json")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        kit_args=f"--portable-root {ROOT}/.runtime/kit-lab --/app/enableTelemetry=false --/telemetry/enableAnonymousData=false --/isaac/startup/ros_bridge_extension=",
    )
    app = launcher.app
    env = None
    try:
        from training.placement_env import PiperPlace

        cfg = get(folder / "config.json")
        worker = execute
        if info.get("turn_probe"):
            from .turn_worker import execute as worker
            from .turn_study import signature

            if get(folder / "turn_files.json") != signature():
                raise RuntimeError("turn protocol changed")
        env = PiperPlace(folder, cfg["envs"], cfg["seed"])
        worker(env, folder, book)
    except Exception:
        (folder / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
