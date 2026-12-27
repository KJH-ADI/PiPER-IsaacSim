"""Evaluate every arm on the same physical trials, including the interlock controls."""

from records import put
from runner import folder_for
from scripts.place_study import digest
from training.waypoint_ppo import PlaceAgent
from training.place_loop import load as load_legacy
from .train import load
from .record import capture
from .policy import Agent, rollout
from .cases import VERSION, evaluation_data, sensor_data


def policy(arm, device):
    m = arm["method"]
    if m == "geometry":
        return None
    path = folder_for(arm["source"]) / ("initial.pt" if m == "initial" else "best.pt")
    if path.is_symlink() or digest(path) != arm["sha256"]:
        raise RuntimeError("checkpoint hash mismatch")
    actor = (PlaceAgent() if m == "legacy" else Agent()).to(device).eval()
    state = (load_legacy if m == "legacy" else load)(path, actor, device)
    if state["seed"] != arm["seed"]:
        raise RuntimeError("wrong model")
    return actor


def run(env, folder, c):
    groups = []
    by_method = {}
    for arm in c["schedule"]:
        if (folder / "STOP").exists():
            return dict(stopped=True)
        idx = len(groups)
        batch = arm["batch"]
        put(
            folder / "progress.json",
            dict(
                phase=f"물성 비교 · {arm['method']} · {arm['fault']}",
                iteration=idx,
                total=len(c["schedule"]),
            ),
        )
        trials = evaluation_data(c, batch)
        camera = sensor_data(c, trials) if arm.get("vision") else None
        actor = policy(arm, env.device)
        kind = arm["method"]
        method = "ppo" if kind == "nominal" else kind
        rollout(
            env,
            trials,
            method,
            actor,
            protected=arm["guard"],
            fault=arm["fault"],
            observation=camera,
        )
        g = capture(env, folder, f"stage_{idx:03d}", **arm)
        groups.append(g)
        if arm["guard"] and arm["fault"] == "none":
            stats = by_method.setdefault(
                kind + ("_depth" if arm.get("vision") else ""),
                dict(successes=0, episodes=0, stops=0, collision=0, drop=0),
            )
            stats["episodes"] += g["episodes"]
            stats["successes"] += g["successes"]
            for key, event in (
                ("stops", "aborted"),
                ("collision", "collision"),
                ("drop", "drop"),
            ):
                stats[key] += g["counts"][event]
        put(
            folder / "progress.json",
            dict(phase="물성 비교", iteration=idx + 1, total=len(c["schedule"])),
        )
    return dict(
        task="domain",
        split=c["split"],
        evaluation=VERSION,
        groups=groups,
        by_method=by_method,
    )
