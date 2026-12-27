"""Hold approach through lowering fixed at the model level. Exchange only the release actor."""

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from domain import study
from domain.config import VERSION, validate, arm
from domain.launch import _start
from records import ROOT, RUNS, get, put
from runner import folder_for, getlock, stop
from scripts import domain_transfer as transfer
from scripts.place_study import digest

BOOK = RUNS / "studies/domain_exchange.json"
SCENES = [208617, 342980, 498320, 700215]
SEEDS = study.PLAN["seeds"]
FORWARD = "stress_open_standard"
REVERSE = "standard_open_stress"
MIXED = {FORWARD: ("stress", "standard"), REVERSE: ("standard", "stress")}
FAMILIES = ("standard", "stress", FORWARD, REVERSE)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signature(base, extra):
    require(
        transfer.signature(base) == extra["signature"], "different supplementary study"
    )
    transfer.check(base, extra, ["train"], False)
    previous = (
        SEEDS
        + transfer.SCENES
        + [
            s
            for part in ("primary", "stress", "faults", "factorial", "camera")
            for s in study.PLAN[part]
        ]
    )
    require(
        len(set(SCENES)) == 4 and not set(SCENES).intersection(previous),
        "overlapping scene seeds",
    )
    return dict(
        files=extra["signature"]["files"]
        | {
            p: digest(ROOT / p)
            for p in ("scripts/domain_exchange.py", "research/level4_exchange.md")
        },
        scenes=SCENES,
        seeds=SEEDS,
        source=dict(
            standard={str(s): base["train"][f"{s}-mixed"] for s in SEEDS},
            stress=extra["train"],
        ),
    )


def recipe(sig, name, seed):
    pair = MIXED[name]
    d = [arm(sig["source"][fam][str(seed)], "ppo") for fam in pair]
    require(all(v["seed"] == seed and v["method"] == "ppo" for v in d), "wrong parent")
    return dict(
        mode="domain",
        task="domain",
        action="compose",
        goal="PPO 열기 폭 교체 진단 모델",
        version=VERSION,
        seed=seed,
        parent=d[0]["source"],
        opening=d[1]["source"],
        parent_hash=d[0]["sha256"],
        opening_hash=d[1]["sha256"],
        family=name,
    )


def derived(cfg):
    """Choose a complete state_dict for inference, without resumption or optimization."""
    import torch
    from domain.policy import Agent, SCHEMA

    def source(tag):
        f = folder_for(cfg[tag]) / "best.pt"
        require(
            not f.is_symlink() and digest(f) == cfg[tag + "_hash"],
            "wrong parent digest",
        )
        v = torch.load(f, map_location="cpu", weights_only=True)
        require(
            v["schema"] == SCHEMA
            and v["evaluation"] == VERSION
            and v["seed"] == cfg["seed"]
            and v["variant"] == "mixed",
            "different policy schema",
        )
        return v

    first, last = source("parent"), source("opening")
    require(
        (first["profile"], last["profile"]) == MIXED[cfg["family"]],
        "different source range",
    )
    merged = exchange(first["agent"], last["agent"])
    Agent().load_state_dict(merged, strict=True)
    return dict(
        schema=SCHEMA,
        evaluation=VERSION,
        seed=cfg["seed"],
        family=cfg["family"],
        agent=merged,
        inference_only=True,
        parent=cfg["parent"],
        opening=cfg["opening"],
    )


def exchange(a, b):
    require(set(a) == set(b), "wrong layer names")
    out = {}
    count = 0
    for name, part in a.items():
        final = name.startswith("actor.5.")
        require(
            part.shape == b[name].shape and part.dtype == b[name].dtype,
            "different layers",
        )
        out[name] = b[name] if final else part
        count += int(final)
    require(count == 4, "unexpected release network")
    return out


def check_policy(path, cfg):
    import torch

    expected = derived(cfg)
    require(not (path / "best.pt").is_symlink(), "invalid checkpoint")
    actor = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    weights = actor.pop("agent")
    truth = expected.pop("agent")
    require(actor == expected and set(weights) == set(truth), "invalid derived model")
    require(all(torch.equal(weights[k], truth[k]) for k in truth), "weight mismatch")
    return dict(
        verified=True,
        policy_sha256=digest(path / "best.pt"),
        parent=cfg["parent"],
        opening=cfg["opening"],
        tensors=len(truth),
        exchanged=4,
    )


def make(cfg, sig):
    import torch

    now = datetime.now().astimezone()
    key = now.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
    f = folder_for(key)
    f.mkdir()
    state = dict(
        id=key,
        mode="domain",
        status="running",
        created=now.isoformat(timespec="seconds"),
        start=time.time(),
        error="",
    )
    put(f / "config.json", cfg)
    put(f / "state.json", state)
    try:
        put(
            f / "versions.json",
            dict(torch=str(torch.__version__), exchange=sig["files"]),
        )
        torch.save(derived(cfg), f / "best.pt")
        audit = check_policy(f, cfg)
        put(f / "audit.json", audit)
        put(
            f / "result.json",
            dict(
                task="domain",
                inference_only=True,
                family=cfg["family"],
                parent=cfg["parent"],
                opening=cfg["opening"],
                policy_sha256=audit["policy_sha256"],
                additional_training=0,
            ),
        )
        state.update(status="completed")
    except BaseException as exc:
        state.update(status="failed", error=str(exc)[:350])
        raise
    finally:
        put(f / "state.json", state | dict(end=time.time()))
    return key


def policies(book, prepare=False, verify=False):
    sources = book["signature"]["source"]
    prepared = [arm() | dict(family="geometry")]
    for name in FAMILIES:
        for seed in SEEDS:
            if name not in MIXED:
                a = arm(sources[name][str(seed)], "ppo")
            else:
                cfg = recipe(book["signature"], name, seed)
                tag = f"{name}-{seed}"
                rec = book["derived"].get(tag)
                if prepare and not rec:
                    key = make(cfg, book["signature"])
                    f = folder_for(key)
                    rec = dict(
                        id=key,
                        hashes={
                            p: digest(f / p)
                            for p in (
                                "config.json",
                                "versions.json",
                                "state.json",
                                "result.json",
                                "audit.json",
                                "best.pt",
                            )
                        },
                    )
                    book["derived"][tag] = rec
                    put(BOOK, book)
                    print(tag, key, "ready", flush=True)
                require(rec is not None, "prepare first")
                f = folder_for(rec["id"])
                require(
                    all(
                        not (f / p).is_symlink() and digest(f / p) == value
                        for p, value in rec["hashes"].items()
                    ),
                    "derived model changed",
                )
                require(
                    get(f / "state.json")["status"] == "completed"
                    and get(f / "config.json") == cfg
                    and get(f / "audit.json")["verified"],
                    "different derived settings",
                )
                if verify:
                    require(
                        check_policy(f, cfg) == get(f / "audit.json"),
                        "derived audit changed",
                    )
                a = arm(cfg["parent"], "ppo") | dict(
                    source=f.name, sha256=rec["hashes"]["best.pt"]
                )
            prepared.append(a | dict(family=name))
    require(len(prepared) == 21 and len(book["derived"]) == 10, "incorrect study size")
    return prepared


def design(book):
    group = policies(book)
    for i, s in enumerate(SCENES):
        for j, profile in enumerate(transfer.PROFILES[:: (-1 if i % 2 else 1)]):
            offset = (5 * i + 3 * j) % len(group)
            schedule = group[offset:] + group[:offset]
            cfg = validate(dict(action="pilot", seed=s, envs=128, profile=profile))
            cfg.update(
                action="benchmark",
                goal="PPO 열기 폭 교차 검증",
                study="exchange",
                split="heldout",
                schedule=schedule,
                iterations=len(schedule),
            )
            yield f"{s}-{profile}", cfg


def trials(book, launch):
    for name, cfg in design(book):
        key = book["jobs"].get(name)
        if not key:
            require(launch, "missing trial " + name)
            key, proc = _start(cfg)
            book["jobs"][name] = key
            put(BOOK, book)
            print(name, key, "running", flush=True)
            try:
                proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    stop(key)
                proc.wait()
                raise
        hashes = study.check(key, cfg)
        if launch and name not in book["digests"]:
            book["digests"][name] = hashes
            put(BOOK, book)
        require(book["digests"][name] == hashes, "trial evidence changed")
        print(name, key, "checked", flush=True)
        yield name, key, cfg


def compare(d, e, a, b, profile):
    import numpy as np
    from scripts.domain_report import with_pairs

    rows = []
    for flag in ("success", "collision", "drop", "detached", "aborted"):
        stat = with_pairs(d[flag], e[flag])
        rows.append(dict(test=profile, method_a=a, method_b=b, metric=flag) | stat)
    pre = None
    if a in MIXED and MIXED[a][0] == b:
        err = np.max(abs(d["actions"][:, :, :8] - e["actions"][:, :, :8]), axis=2)
        opening = np.abs(d["actions"][:, :, 8] - e["actions"][:, :, 8]) * 23
        executed = (d["abort_tick"] < 0) & (e["abort_tick"] < 0)
        pre = dict(
            test=profile,
            method_a=a,
            method_b=b,
            pairs=int(err.size),
            first8_max=float(err.max()),
            first8_mae=float(
                abs(d["actions"][:, :, :8] - e["actions"][:, :, :8]).mean()
            ),
            first8_within_1e_minus5=int((err < 1e-5).sum()),
            both_released=int(executed.sum()),
            target_gap_change_mm=float(opening[executed].mean())
            if executed.any()
            else None,
        )
        for key in ("grasp", "lift", "transport", "lowered", "aborted"):
            pre[key + "_distinct"] = int((d[key] != e[key]).sum())
        for row in rows:
            row["both_released_trials"] = pre["both_released"]
    return rows, pre


def tables(book, out, verify):
    import numpy as np
    from domain import audit, cases
    from scripts.domain_report import (
        original,
        metrics,
        NAMES,
        TYPES,
        written,
        budget_row,
    )

    policies(book, verify=True)
    pool = defaultdict(list)
    metadata = []
    details = []
    costs = []
    compare_views = {}
    for name, key, cfg in trials(book, False):
        path = folder_for(key)
        proof = get(path / "audit.json")
        if verify:
            require(audit.audit(path) == proof, "changed audit")
        costs.append(budget_row("exchange", name, key))
        expected = cases.evaluation_data(cfg)
        seed = cfg["seed"]
        profile = cfg["profile"]
        if seed in compare_views:
            cols = [4, 5, 6, 10, 11]
            require(
                np.array_equal(compare_views[seed][:, cols], expected[:, cols]),
                "different colors or poses",
            )
        compare_views[seed] = expected
        metadata.extend(
            dict(id=key, scene_seed=seed, test=profile, index=j, **original(row))
            for j, row in enumerate(expected)
        )
        groups = get(path / "result.json")["groups"]
        require(len(groups) == 21, "missing group")
        for i, g in enumerate(groups):
            require(
                all(g[k] == v for k, v in cfg["schedule"][i].items()),
                "changed schedule",
            )
            src = path / (g["stem"] + ".npz")
            require(
                not src.is_symlink() and digest(src) == proof["groups"][i]["sha256"],
                "changed archive",
            )
            with np.load(src, allow_pickle=False) as raw:
                require(np.array_equal(raw["cases"], expected), "mismatched pair")
                d = {k: raw[k] for k in (*NAMES, *TYPES, "actions")}
            fam = g["family"]
            model = g["seed"]
            pool[profile, fam, model].append(d)
            for j in range(len(expected)):
                line = dict(
                    id=key,
                    scene_seed=seed,
                    test=profile,
                    index=j,
                    group=i,
                    family=fam,
                    model_seed=model,
                )
                line.update(
                    {
                        k: int(d[k][j])
                        for k in (
                            "success",
                            "grasp",
                            "lift",
                            "transport",
                            "drop",
                            "collision",
                            "detached",
                            "aborted",
                            "stable",
                            "code",
                            "abort_tick",
                        )
                    }
                )
                line["open_goal_mm"] = (
                    45 + 23 * float(d["actions"][j, -1])
                    if d["abort_tick"][j] < 0
                    else None
                )
                details.append(line)
    require(
        len(details) == 21504 and len(compare_views) == 4 and len(metadata) == 1024,
        "incomplete study",
    )
    report = dict(
        verified=True,
        source=book["signature"]["source"],
        derived={k: v["id"] for k, v in book["derived"].items()},
        runs=book["jobs"],
        episodes=len(details),
        wall_s=round(sum(r["wall_s"] for r in costs), 3),
        additional_training=0,
        results={},
        comparisons={},
        earlier_actions={},
    )
    outcomes = []
    contrasts = []
    seeds = []
    stages = []
    for profile in transfer.PROFILES:
        values = {}
        profiles = {}
        for fam in ("geometry", *FAMILIES):
            chunks = []
            for s in [None] if fam == "geometry" else SEEDS:
                group = pool[profile, fam, s]
                require(len(group) == 4, "missing trials")
                z = {k: np.concatenate([v[k] for v in group]) for k in group[0]}
                seeds.append(dict(test=profile, family=fam, seed=s) | metrics(z))
                chunks.append(z)
            data = {k: np.stack([chunk[k] for chunk in chunks]) for k in chunks[0]}
            profiles[fam] = metrics(data)
            values[fam] = data
            outcomes.append(dict(test=profile, family=fam) | profiles[fam])
        report["results"][profile] = profiles
        for a, b in [
            (FORWARD, "stress"),
            (REVERSE, "standard"),
            (FORWARD, "standard"),
            (REVERSE, "stress"),
        ] + [(k, "geometry") for k in FAMILIES]:
            res, pre = compare(values[a], values[b], a, b, profile)
            contrasts.extend(res)
            if pre:
                stages.append(pre)
                report["earlier_actions"][profile + "_" + a] = pre
                report["comparisons"][profile + "_" + a] = {
                    v["metric"]: v
                    for v in res
                    if v["metric"] in ("success", "collision")
                }
        print(
            profile,
            [
                (k, v["successes"], v["episodes"], v["collision"])
                for k, v in profiles.items()
            ],
        )
    for name, rows in (
        ("exchange", outcomes),
        ("exchange_contrasts", contrasts),
        ("exchange_stages", stages),
        ("exchange_seeds", seeds),
        ("exchange_scenes", metadata),
        ("exchange_cases", details),
        ("exchange_budget", costs),
    ):
        written(out, name, rows)
    put(out / "domain_exchange.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "run", "report", "verify"])
    phase = p.parse_args().phase
    with BOOK.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sig = signature(get(study.BOOK), get(transfer.BOOK))
        book = get(BOOK, dict(signature=sig, derived={}, jobs={}, digests={}))
        require(sig == book["signature"], "changed plans")
        if phase == "prepare":
            slot = getlock()
            require(slot is not None, "finish the current job first")
            with slot:
                policies(book, prepare=True, verify=True)
        elif phase == "run":
            list(trials(book, True))
        elif phase == "report":
            tables(book, ROOT / "research", False)
        else:
            with TemporaryDirectory(dir=ROOT / ".runtime") as t:
                tables(book, Path(t), True)
                for name in Path(t).iterdir():
                    require(
                        digest(name) == digest(ROOT / "research" / name.name),
                        "changed table " + name.name,
                    )
                print("all matched trials and derived weights verified")


if __name__ == "__main__":
    main()
