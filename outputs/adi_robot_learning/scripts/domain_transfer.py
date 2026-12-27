"""Paired replication on fresh scenes after changing only the training distribution."""

import argparse
import fcntl
from collections import defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path
from domain import study
from domain.config import arm, validate
from domain.launch import _start
from runner import folder_for, stop
from records import ROOT, RUNS, get, put
from scripts.place_study import digest

BOOK = RUNS / "studies/domain_transfer.json"
SCENES = [169345, 580267, 407853, 182391]
SEEDS = study.PLAN["seeds"]
PROFILES = ("standard", "stress")


def require(value, msg):
    if not value:
        raise ValueError(msg)


def signature(base):
    require(
        base["files"] == study.signature() and base["plan"] == study.PLAN,
        "changed physical setup",
    )
    used = study.PLAN["seeds"] + [
        s
        for part in ("primary", "stress", "camera", "factorial", "faults")
        for s in study.PLAN[part]
    ]
    require(not set(used).intersection(SCENES), "reused scene seed")
    return dict(
        files=base["files"]
        | {
            f: digest(ROOT / f)
            for f in ("research/level4_transfer.md", "scripts/domain_transfer.py")
        },
        train=base["train"],
        test=SCENES,
        seeds=SEEDS,
    )


def training():
    for seed in SEEDS:
        c = validate(
            dict(
                action="train",
                variant="mixed",
                seed=seed,
                **(study.PLAN["train"] | dict(profile="stress")),
            )
        )
        yield str(seed), c


def design(base, book):
    group = [arm() | dict(family="geometry")]
    for kind in PROFILES:
        for s in SEEDS:
            source = (
                base["train"][f"{s}-mixed"]
                if kind == "standard"
                else book["train"][str(s)]
            )
            require(
                get(folder_for(source) / "config.json")["profile"] == kind,
                "wrong training profile",
            )
            group.append(arm(source, "ppo") | dict(family=kind))
    for i, seed in enumerate(SCENES):
        for j, kind in enumerate(PROFILES[:: (-1 if i % 2 else 1)]):
            pivot = (i * 5 + j * 3) % len(group)
            schedule = group[pivot:] + group[:pivot]
            cfg = validate(dict(action="pilot", seed=seed, envs=128, profile=kind))
            cfg.update(
                goal="학습 범위 교차 평가",
                action="benchmark",
                split="heldout",
                study="transfer",
                iterations=len(schedule),
                schedule=schedule,
            )
            yield f"{seed}-{kind}", cfg


def check(base, book, subset, launch):
    for label, cfg in study.design():
        require(
            study.check(base["train"][label], cfg) == base["digests"]["train/" + label],
            "base model changed",
        )
    result = []
    for part in subset:
        jobs = training() if part == "train" else design(base, book)
        for name, cfg in jobs:
            require(signature(base) == book["signature"], "recipe changed")
            tag = part + "/" + name
            key = book[part].get(name)
            if key is None:
                if not launch:
                    raise ValueError("missing job " + tag)
                key, proc = _start(cfg)
                book[part][name] = key
                put(BOOK, book)
                print(tag, key, "running", flush=True)
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    if proc.poll() is None:
                        stop(key)
                    proc.wait()
                    raise
            expected = study.check(key, cfg)
            if launch and tag not in book["digests"]:
                book["digests"][tag] = expected
                put(BOOK, book)
                print(tag, key, "checked", flush=True)
            require(book["digests"][tag] == expected, "changed evidence")
            result.append((part, name, key, cfg))
    return result


def tables(out, base, book, refresh):
    import numpy as np
    from scripts.domain_report import (
        budget_row,
        learning,
        metrics,
        with_pairs,
        written,
        TYPES,
        NAMES,
        original,
    )
    from domain import audit, cases

    jobs = check(base, book, ["train", "test"], False)
    budgets = []
    trained = []
    scenes = []
    detail = []
    store = defaultdict(list)
    original_views = {}
    ids = set()
    for part, name, key, cfg in jobs:
        require(key not in ids, "duplicated ID")
        ids.add(key)
        p = folder_for(key)
        a = get(p / "audit.json")
        if refresh:
            require(audit.audit(p) == a, "changed trace")
        budgets.append(budget_row(part, name, key))
        if part == "train":
            trained.append((name, key, cfg))
            continue
        trial = cases.evaluation_data(cfg)
        seed = cfg["seed"]
        kind = cfg["profile"]
        if seed in original_views:
            ref = original_views[seed]
            require(
                np.array_equal(ref[:, [4, 5, 6, 10, 11]], trial[:, [4, 5, 6, 10, 11]]),
                "different poses or colors",
            )
        original_views[seed] = trial
        scenes.extend(
            dict(id=key, scene_seed=seed, index=i, test=kind, **original(row))
            for i, row in enumerate(trial)
        )
        groups = get(p / "result.json")["groups"]
        require(len(groups) == 11, "incomplete comparison")
        for i, g in enumerate(groups):
            require(
                all(g[k] == v for k, v in cfg["schedule"][i].items()),
                "wrong controller",
            )
            f = p / (g["stem"] + ".npz")
            require(
                not f.is_symlink() and digest(f) == a["groups"][i]["sha256"],
                "trace hash mismatch",
            )
            with np.load(f, allow_pickle=False) as raw:
                require(np.array_equal(raw["cases"], trial), "wrong trials")
                d = {k: raw[k] for k in NAMES + TYPES}
            fam = g["family"]
            n = g["seed"]
            store[kind, fam, n].append(d)
            for idx in range(len(trial)):
                line = dict(
                    id=key,
                    group=i,
                    index=idx,
                    test=kind,
                    scene_seed=seed,
                    family=fam,
                    model_seed=n,
                )
                line.update(
                    {k: int(d[k][idx]) for k in (*NAMES, "code", "abort", "abort_tick")}
                )
                detail.append(line)
    require(len(detail) == 11264 and len(original_views) == 4, "test count")
    steps, selected = learning(trained)
    comparisons = []
    outcomes = []
    seeds = []
    summary = dict(
        verified=True,
        original=base["train"],
        train=book["train"],
        runs=book["test"],
        episodes=len(detail),
        learning_episodes=sum(z["train_episodes"] for z in budgets),
        selected=selected,
        wall_s=round(sum(x["wall_s"] for x in budgets), 3),
        peak_mib=max(x["gpu_peak_system_mib"] for x in budgets),
        results={},
        contrasts={},
    )
    for kind in PROFILES:
        results = {}
        values = {}
        for fam in ("geometry", *PROFILES):
            parts = []
            for seed in [None] if fam == "geometry" else SEEDS:
                chunks = store[kind, fam, seed]
                require(len(chunks) == 4, "missing arm")
                arr = {
                    k: np.concatenate([item[k] for item in chunks]) for k in chunks[0]
                }
                parts.append(arr)
                seeds.append(dict(test=kind, family=fam, seed=seed) | metrics(arr))
            v = {k: np.stack([item[k] for item in parts]) for k in parts[0]}
            stats = metrics(v)
            rates = v["success"].mean(axis=1)
            results[fam] = dict(stats, low=float(rates.min()), high=float(rates.max()))
            values[fam] = v["success"]
            outcomes.append(dict(test=kind, family=fam) | results[fam])
        summary["results"][kind] = results
        for left, right in [
            ("stress", "standard"),
            ("standard", "geometry"),
            ("stress", "geometry"),
        ]:
            comp = dict(test=kind, method_a=left, method_b=right) | with_pairs(
                values[left], values[right]
            )
            summary["contrasts"][f"{kind}_{left}_{right}"] = comp
            comparisons.append(comp)
        print(
            kind, [(tag, x["successes"], x["episodes"]) for tag, x in results.items()]
        )
    for name, rows in [
        ("transfer", outcomes),
        ("transfer_contrasts", comparisons),
        ("transfer_learning", steps),
        ("transfer_budget", budgets),
        ("transfer_seeds", seeds),
        ("transfer_scenes", scenes),
        ("transfer_cases", detail),
    ]:
        written(out, name, rows)
    put(out / "domain_transfer.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "test", "all", "report", "verify"])
    a = parser.parse_args()
    with BOOK.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = get(study.BOOK)
        book = get(BOOK, dict(signature=signature(base), train={}, test={}, digests={}))
        require(book["signature"] == signature(base), "changed supplemental design")
        if a.phase in ["train", "test", "all"]:
            if a.phase == "test":
                check(base, book, ["train"], False)
            check(
                base, book, ["train", "test"] if a.phase == "all" else [a.phase], True
            )
        elif a.phase == "report":
            tables(ROOT / "research", base, book, False)
        else:
            with TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
                tables(Path(tmp), base, book, True)
                for path in Path(tmp).iterdir():
                    require(
                        digest(path) == digest(ROOT / "research" / path.name),
                        "changed " + path.name,
                    )
                print("all matched trials verified")


if __name__ == "__main__":
    main()
