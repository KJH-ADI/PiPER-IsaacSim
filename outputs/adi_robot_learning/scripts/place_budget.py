"""Account once for each placement job, including the stopped pilot and restarts."""

import argparse
import csv
import json
from collections import defaultdict
from records import get, ROOT, RUNS
from runner import folder_for

PILOTS = """
20261226-130917-00caa6
20261226-130949-cb7cbf
20261226-131015-dba007
20261226-131135-872b6d
20261226-131356-3380ef
20261226-131503-421af7
20261226-131545-0efe1c
20261226-131749-a7ea45
20261226-132033-531d58
20261226-132057-c73759
20261226-132307-abae4c
20261226-132403-f3d6c1
20261226-132434-2a642b
""".strip().split()


def scopes(pilot):
    yield "development", PILOTS
    if pilot:
        return
    book = get(RUNS / "studies/level3.json")
    summary = get(ROOT / "research/placement_summary.json", {})
    if not summary.get("verified") or book["test"] != summary["test_ids"]:
        raise ValueError("study results required")
    yield "training", list(book["train"].values())
    yield "test", list(book["test"].values())
    gallery = get(RUNS / "gallery/cases.json")
    extra = sorted(
        {v for files in gallery["videos"].values() for v in files.values()}
        - set(book["test"].values())
    )
    if len(extra) != 6:
        raise ValueError("incomplete gallery")
    yield "gallery", extra
    review = get(RUNS / "gallery/release.json")
    if not review["chosen_after_review"] or len(review["videos"]) != 2:
        raise ValueError("incomplete release example")
    yield "illustration", review["videos"]
    edges = get(ROOT / "research/placement_edges.json")
    if not edges["verified"]:
        raise ValueError("unverified supplement")
    yield "edges", [edges["id"]]
    turn = get(ROOT / "research/placement_turn.json")
    if turn is not None:
        if not turn.get("verified"):
            raise ValueError("unverified full rotation")
        yield "turn", [turn["id"]]
        movie = get(ROOT / "research/placement_turn_video.json")
        if movie is not None:
            if movie["origin"] != turn["id"] or len(movie["videos"]) != 4:
                raise ValueError("incorrect angle examples")
            yield "turn_video", movie["videos"]


def cost(scope, key):
    folder = folder_for(key)
    cfg, state, result = [
        get(folder / (n + ".json"), {}) for n in ("config", "state", "result")
    ]
    mode = cfg["mode"]
    if cfg["task"] != "place" or (
        state["status"] != "completed" and key != "20261226-132033-531d58"
    ):
        raise ValueError("check status " + key)

    def logged(name):
        path = folder / (name + ".jsonl")
        return (
            [json.loads(s) for s in path.read_text().splitlines()]
            if path.is_file()
            else []
        )

    training = dev = controls = policy = physics = 0
    if mode in ("train", "resume"):
        training = sum(len(r["episodes"]) for r in logged("training"))
        dev = sum(r["episodes"] for r in logged("validation"))
    elif mode == "evaluate":
        policy = result["episodes"]
        controls = sum(v["episodes"] for v in result["diagnostics"].values())
    elif scope == "edges":
        physics = sum(g["episodes"] for g in result["edge_groups"])
    elif scope == "turn":
        physics = sum(g["episodes"] for g in result["turn_groups"])
    elif mode == "probe":
        physics = cfg["envs"] * len(list(folder.glob("*.npz")))
        if "sweep_grid" in result:
            physics += len((folder / "clearance.csv").read_text().splitlines()) - 1
    elif mode != "render":
        raise ValueError(mode)
    return dict(
        scope=scope,
        run=key,
        mode=mode,
        version=cfg.get("place_version", 1),
        source=cfg.get("source", ""),
        status=state["status"],
        training=training,
        development=dev,
        policy_evaluation=policy,
        paired_controls=controls,
        additional_physics=physics,
        episodes=training + dev + policy + controls + physics,
        rendered_frames=len(list(folder.glob("frame_*.png"))),
        wall_seconds=round(state["end"] - state["start"], 3),
        device_peak_mib=state.get("peak_gpu_total_used_mib", 0),
        api_cost=result.get("api_cost", 0),
    )


def exploration():
    """Summarize sampled training actions separately from the common pose scores."""
    book = get(RUNS / "studies/level3.json")
    if len(book["models"]) != 20:
        raise ValueError("complete all training records first")
    fields = ("success", "grasp", "lift", "transport", "drop", "collision")
    for tag, key in book["train"].items():
        seed, mode = tag.split("-", 1)
        folder = folder_for(key)
        metrics = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        if [r["iteration"] for r in metrics] != list(range(1, 41)):
            raise ValueError("incomplete trajectory")
        n = get(folder / "config.json")["envs"]
        for start in range(0, 40, 5):
            v = metrics[start : start + 5]
            yield dict(
                seed=int(seed),
                condition=mode,
                run=key,
                first_step=start + 1,
                last_step=start + 5,
                episodes=len(v) * n,
                **{k: sum(round(n * r[k + "_rate"]) for r in v) for k in fields},
                start_noise_multiplier=v[0]["noise"],
                end_noise_multiplier=v[-1]["noise"],
                lr_final=v[-1]["effective_lr"],
                mean_reward=sum(r["reward"] for r in v) / len(v),
            )


def export(name, items):
    target = ROOT / "research" / f"placement_{name}.csv"
    tmp = target.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    tmp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Only print the historical development costs.",
    )
    p.add_argument(
        "--exploration",
        action="store_true",
        help="Export five-update training blocks only",
    )
    args = p.parse_args()
    if args.exploration:
        export("exploration", list(exploration()))
        return
    items = []
    for scope, ids in scopes(args.pilot):
        rows = [cost(scope, key) for key in ids]
        items.extend(rows)
        totals = defaultdict(float)
        for row in rows:
            for k in (
                "training",
                "development",
                "policy_evaluation",
                "paired_controls",
                "additional_physics",
                "episodes",
                "wall_seconds",
                "api_cost",
            ):
                totals[k] += row[k]
        print(scope, len(rows), {k: round(v, 3) for k, v in totals.items()})
    if len({r["run"] for r in items}) != len(items):
        raise ValueError("duplicate run")
    if not args.pilot:
        export("budget", items)
        export("exploration", list(exploration()))


if __name__ == "__main__":
    main()
