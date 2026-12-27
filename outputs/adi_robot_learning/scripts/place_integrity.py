"""Read-only verification of the exported placement study with stock Python 3.12."""

import argparse
from collections import Counter
import csv
import hashlib
import math

from records import ROOT, RUNS, get
from runner import folder_for
from .place_study import study_hashes, PLAN

DATA = ROOT / "research"


def table(name):
    with (DATA / f"placement_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_file(path, hexdigest):
    ensure(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(ROOT),
        f"missing file {path.name}",
    )
    with path.open("rb") as stream:
        ensure(
            hashlib.file_digest(stream, "sha256").hexdigest() == hexdigest,
            f"changed {path}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary",
        action="store_true",
        help="Skip the videos and separate boundary study.",
    )
    args = parser.parse_args()
    report = get(DATA / "placement_summary.json", {})
    manifest = get(RUNS / "studies/level3.json")
    ensure(
        report.get("verified") and report["plan"] == manifest["plan"] == PLAN,
        "missing confirmed study",
    )
    ensure(study_hashes() == manifest["files"], "frozen code changed")
    ensure(manifest["poses"] == report["poses_sha256"], "pose digest differs")
    for phase in ("train", "test"):
        ensure(
            report[phase + "_ids"] == manifest[phase] and len(manifest[phase]) == 20,
            phase,
        )
    for tag, signature in manifest["models"].items():
        check_file(folder_for(manifest["train"][tag]) / "best.pt", signature)
    digests = get(DATA / "placement_sha256.json")
    for name, d in digests.items():
        key, base = name.split("/")
        check_file(folder_for(key) / base, d)
    print("verified file digests", len(digests), flush=True)
    seeds = PLAN["seeds"]
    comparison = table("controls")
    expected = PLAN["test"]["envs"] * PLAN["test"]["batches"]
    required = {
        "metrics": 20,
        "learning": 180,
        "training": 20,
        "gap": 60,
        "gap_angles": 240,
        "matched": 20 * expected,
        "contrasts": 55,
        "response": 75,
        "exploration": 160,
        "positions": 720,
    }
    ensure(len(comparison) == 60, "missing control")
    for label, n in required.items():
        ensure(len(table(label)) == n, label + " size")
    controls = {}
    for row in comparison:
        m = row["method"]
        label = row["condition"] if m == "policy" else m
        s = int(row["seed"])
        key = row["test_id"]
        ensure(key == manifest["test"][f"{s}-{row['condition']}"], "arm ID")
        ensure(
            row["model"] == manifest["train"][f"{s}-{row['condition']}"], "source ID"
        )
        folder = folder_for(key)
        episodes = get(folder / ("episodes.json" if m == "policy" else m + ".json"))
        ok = sum(x["code"] == 0 for x in episodes)
        ensure(
            (label, s) not in controls and len(episodes) == int(row["n"]) == expected,
            "arm or budget",
        )
        ensure(
            ok
            == int(row["successes"])
            == report["rates"][label]["by_seed"][seeds.index(s)],
            "episode counts",
        )
        for event, values in report["events"][label].items():
            ensure(
                sum(bool(x[event]) for x in episodes)
                == values[seeds.index(s)]
                == int(row[event]),
                event,
            )
        controls[label, s] = ok
    for label, stat in report["rates"].items():
        avg = sum(controls[label, s] for s in seeds) * 100 / (expected * len(seeds))
        ensure(math.isclose(avg, stat["mean_pct"], abs_tol=1e-9), "mean rate")
        if label != "xy_yaw":
            delta = report["rates"]["xy_yaw"]["mean_pct"] - avg
            ensure(
                math.isclose(
                    delta,
                    report["contrasts"]["full_minus_" + label]["delta_pp"],
                    abs_tol=1e-9,
                ),
                "matched effect",
            )
    print(
        len(controls) * expected,
        "method episodes, all event totals and contrasts verified",
    )
    if args.primary:
        return
    edges = get(DATA / "placement_edges.json")
    edge_dir = folder_for(edges["id"])
    ensure(get(edge_dir / "audit.json")["totals"] == edges["totals"], "edge audit")
    rows = table("edges")
    ensure(
        len(rows) == 46 and sum(int(r["n"]) for r in rows) == 5888, "boundary budget"
    )
    for r in rows:
        name = "edge_" + (r["seed"] or "0") + "_" + r["condition"] + ".npz"
        check_file(edge_dir / name, r["trace_sha256"])
    turn = get(DATA / "placement_turn.json")
    turn_count = 0
    if turn is not None:
        from .turn_study import stem, signature, POSE_SEED

        tdir = folder_for(turn["id"])
        check = get(tdir / "audit.json")
        ensure(
            check["verified"]
            and check["totals"] == turn["totals"]
            and check["seed"] == POSE_SEED,
            "full-turn result",
        )
        ensure(get(tdir / "turn_files.json") == signature(), "full-turn code")
        raw = table("turn")
        ensure(
            len(raw) == 78
            and len({(v["batch"], v["seed"], v["condition"]) for v in raw}) == 78,
            "full-turn groups",
        )
        turn_count = sum(int(r["n"]) for r in raw)
        ensure(turn_count == 9984, "full-turn budget")
        ensure(
            (DATA / "placement_turn.csv").read_bytes()
            == (tdir / "turn_summary.csv").read_bytes(),
            "full-turn summary",
        )
        for r in raw:
            key = stem(r["batch"], r["condition"], r["seed"])
            check_file(tdir / (key + ".npz"), r["trace_sha256"])
            check_file(tdir / (key + ".json"), r["result_sha256"])
        with (tdir / "turn_trials.csv").open(encoding="utf-8-sig", newline="") as f:
            trials = list(csv.DictReader(f))
        ensure(len(trials) == turn_count, "full-turn trial files")
        for label, v in turn["totals"].items():
            items = [x for x in trials if x["condition"] == label]
            ensure(len(items) == v["n"], "full-turn denominator")
            for event in [
                "grasp",
                "lift",
                "transport",
                "stable",
                "success",
                "collision",
                "drop",
            ]:
                ensure(
                    sum(int(x[event]) for x in items) == v[event], "full-turn " + event
                )
        print("verified full-turn groups", len(raw), "episodes", turn_count)
    gallery = get(DATA / "placement_videos.json")["movies"] + [
        get(DATA / "placement_release.json")["video"]
    ]
    ensure(
        {r["filename"]: r["frames"] for r in gallery}
        == {"placement.mp4": 340, "comparison.mp4": 170, "release.mp4": 85},
        "movie selection",
    )
    turn_movie = get(DATA / "placement_turn_video.json")
    if turn_movie:
        ensure(
            turn_movie["origin"] == turn["id"] and turn_movie["video"]["frames"] == 170,
            "angle video",
        )
        check_file(
            folder_for(turn_movie["extract"]) / "replay.npz", turn_movie["trace_sha256"]
        )
        gallery.append(turn_movie["video"])
    for r in gallery:
        check_file(RUNS / "gallery" / r["filename"], r["sha256"])
    jobs = table("budget")
    ensure(len(jobs) == len({j["run"] for j in jobs}), "duplicate jobs")
    episodes = Counter()
    for j in jobs:
        episodes[j["scope"]] += int(j["episodes"])
    ensure(
        episodes
        == Counter(
            development=26816, training=128000, test=23040, edges=5888, turn=turn_count
        ),
        "experiment accounting",
    )
    print(
        "verified additional 46 groups,", len(gallery), "videos and", len(jobs), "jobs"
    )


if __name__ == "__main__":
    main()
