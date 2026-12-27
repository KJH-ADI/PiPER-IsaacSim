"""Audit the guard rule on both *recorded* streams, without altering either replay."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from domain.audit import first_stop, require
from records import RUNS, ROOT, get
from runner import folder_for
from scripts.place_study import digest
from scripts.domain_report import written


def traces(folder, group, hashes):
    path = folder / (group["stem"] + ".npz")
    require(not path.is_symlink() and digest(path) == hashes["sha256"], "trace changed")
    with np.load(path, allow_pickle=False) as d:
        return {
            k: d[k]
            for k in (
                "cases",
                "sensed",
                "states",
                "inputs",
                "command",
                "force_n",
                "success",
                "abort_tick",
                "abort",
                "grasp",
                "empty_start",
                "transfer_started",
                "drop",
            )
        }


def check():
    extra = get(ROOT / "research/domain_bias.json")
    book = get(RUNS / "studies/domain_bias.json")
    require(extra["verified"] and extra["runs"] == book["jobs"], "run bias verify")
    counts = {}
    events = []
    for name, key in book["jobs"].items():
        seed, level = map(int, name.split("-"))
        f = folder_for(key)
        audit = get(f / "audit.json")
        groups = get(f / "result.json")["groups"]
        require(audit["verified"] and len(groups) == 12, "unverified")
        c = counts.setdefault(level, Counter())
        for i, a in enumerate(groups):
            if not a["guard"]:
                continue
            b = a | dict(guard=False)
            j = next(
                j
                for j, v in enumerate(groups)
                if all(
                    v[k] == b[k]
                    for k in ("guard", "method", "seed", "vision", "fault", "source")
                )
            )
            data = [traces(f, groups[n], audit["groups"][n]) for n in (i, j)]
            on, off = data
            for k in ["cases", "sensed"]:
                require(np.array_equal(on[k], off[k]), "wrong pair")
            decisions = [
                first_stop(
                    v["states"],
                    v["force_n"],
                    v["sensed"][:, 0],
                    v["sensed"][:, 3],
                    True,
                )
                for v in data
            ]
            stop, why = decisions[0]
            require(
                np.array_equal(stop, on["abort_tick"])
                and np.array_equal(why, on["abort"]),
                "different decision",
            )
            replay, reason = decisions[1]
            pre = (replay >= 0) & (replay <= 240)
            c.update(
                pairs=len(stop),
                on_stop=int((stop >= 0).sum()),
                replay_stop=int((replay >= 0).sum()),
                paired_stop_different=int(((stop >= 0) != (replay >= 0)).sum()),
                paired_grasp_different=int((on["grasp"] != off["grasp"]).sum()),
                paired_success_different=int((on["success"] != off["success"]).sum()),
                off_empty_starts=int(off["empty_start"].sum()),
                replay_block_before_start=int(pre.sum()),
                replay_block_blank=int((pre & off["empty_start"]).sum()),
                replay_unconfirmed=int((reason == 1).sum()),
                replay_stop_on_off_success=int(((replay >= 0) & off["success"]).sum()),
            )

            for q in np.flatnonzero(
                (on["success"] != off["success"])
                | (on["grasp"] != off["grasp"])
                | (on["drop"] != off["drop"])
                | ((stop >= 0) != (replay >= 0))
            ):

                def xy_mm(n):
                    return float(
                        1000
                        * np.linalg.norm(
                            on["states"][n, q, 8:10] - off["states"][n, q, 8:10]
                        )
                    )

                row = dict(
                    bias_mm=level,
                    id=key,
                    scene_seed=seed,
                    index=int(q),
                    group_on=i,
                    group_off=j,
                    method=a["method"],
                    model_seed=a["seed"],
                    stop_tick=stop[q],
                    replay_tick=replay[q],
                    xy_gap_start_mm=xy_mm(0),
                    xy_gap_at_96_mm=xy_mm(96),
                    xy_gap_at_144_mm=xy_mm(144),
                    max_gripper_cmd_gap_mm=1000
                    * np.max(
                        np.abs(
                            on["command"][:144, q, 6:8] - off["command"][:144, q, 6:8]
                        )
                    ),
                    max_joint_cmd_gap_rad=np.max(
                        np.abs(on["command"][:144, q, :6] - off["command"][:144, q, :6])
                    ),
                    approach_input_gap=np.max(
                        np.abs(on["inputs"][0, q] - off["inputs"][0, q])
                    ),
                )
                for tag, v in (("on", on), ("off", off)):
                    row.update(
                        {
                            tag + "_" + z: int(v[z][q])
                            for z in (
                                "success",
                                "grasp",
                                "empty_start",
                                "transfer_started",
                                "drop",
                            )
                        }
                    )
                    row[tag + "_left_n"] = v["force_n"][144, q, 0]
                    row[tag + "_right_n"] = v["force_n"][144, q, 1]
                events.append(row)
    rows = [dict(bias_mm=x, **counts[x]) for x in sorted(counts)]
    for row in rows:
        require(row["pairs"] == 1536, "pair count")
        print(row)
    return rows, events


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    research = ROOT / "research"
    with TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        out = Path(tmp) if args.verify else research
        summary, events = check()
        written(out, "replay", summary)
        written(out, "disagreements", events)
        if args.verify:
            for f in out.iterdir():
                require(digest(f) == digest(research / f.name), "changed " + f.name)
        print(len(events), "detailed comparisons")
