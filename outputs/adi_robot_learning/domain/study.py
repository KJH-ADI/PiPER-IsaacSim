"""Prespecified, resumable, single-GPU study. Never runs as a service."""

import argparse
import fcntl
import re
from records import ROOT, RUNS, get, put
from runner import stop, folder_for
from scripts.place_study import digest
from .config import validate, arm, schedule, VERSION
from .launch import hashes, _start

PLAN = get(ROOT / "configs/domain_study.json")
BOOK = RUNS / "studies/domain.json"


def design():
    for i, seed in enumerate(PLAN["seeds"]):
        for label in PLAN["variants"][:: (-1 if i % 2 else 1)]:
            yield (
                f"{seed}-{label}",
                validate(
                    dict(action="train", variant=label, seed=seed, **PLAN["train"])
                ),
            )


def signature():
    extra = (
        "configs/domain_study.json",
        "research/level4_frozen.md",
        "scripts/edge_study.py",
        "scripts/audit.py",
        "scripts/place_policy_check.py",
    )
    return hashes() | {p: digest(ROOT / p) for p in extra}


def check(key, c):
    f = folder_for(key)
    state = get(f / "state.json")
    if state["status"] != "completed":
        raise ValueError(f"{key} {state['status']} {state['error']}")
    if get(f / "config.json") != c or get(f / "versions.json")["domain"] != hashes():
        raise ValueError(f"different settings {key}")
    result = get(f / "result.json")
    verification = get(f / "audit.json")
    if result["evaluation"] != VERSION or not verification["verified"]:
        raise ValueError(f"audit failed {key}")
    if c["action"] == "train":
        if (
            verification["training_checked"] != 6240
            or result["training_episodes"] != 6240
            or result["episodes"] != 32
            or result["split"] != "development"
        ):
            raise ValueError("training budget")
        if result["policy_sha256"] != digest(f / "best.pt"):
            raise ValueError("model changed")
    else:
        if verification["episodes"] != c["envs"] * len(c["schedule"]):
            raise ValueError("test budget")
    return {
        fn: digest(f / fn)
        for fn in (
            ["best.pt", "initial.pt", "metrics.jsonl", "validation.jsonl"]
            if c["action"] == "train"
            else []
        )
        + ["config.json", "state.json", "result.json", "audit.json", "colliders.npz"]
    }


def testdesign(book, part):
    active = [arm()] + [
        arm(book["train"][f"{seed}-mixed"], "ppo") for seed in PLAN["seeds"]
    ]
    if part in ("primary", "stress"):
        active.extend(
            arm(book["train"][f"{seed}-nominal"], "nominal") for seed in PLAN["seeds"]
        )
    if part == "primary":
        from scripts.edge_study import ensure_models

        previous = ensure_models()
        active.extend(
            arm(previous["train"][f"{seed}-xy_yaw"], "legacy") for seed in PLAN["seeds"]
        )
        active.extend(
            arm(book["train"][f"{seed}-mixed"], "initial") for seed in PLAN["seeds"]
        )
    for i, seed in enumerate(PLAN[part]):
        off = (i * 5) % len(active)
        scheduled = schedule(active[off:] + active[:off], 1, part == "faults")
        cfg = validate(
            dict(
                action="pilot",
                envs=128,
                profile="stress" if part == "stress" else "standard",
                seed=seed,
            )
        )
        split = {
            "primary": "heldout",
            "stress": "heldout",
            "faults": "guard",
            "factorial": "sweep",
            "camera": "vision",
        }[part]
        if part == "camera":
            source = book["sensors"][str(seed)]
            f = folder_for(source)
            if get(f / "state.json")["status"] != "completed":
                raise RuntimeError("render first")
            cfg.update(camera_id=source, camera_hash=digest(f / "measurements.npz"))
            scheduled = scheduled + [s | dict(vision=True) for s in scheduled]
        cfg.update(
            goal="물성 비교 · " + part,
            action="benchmark",
            study=part,
            split=split,
            iterations=len(scheduled),
            schedule=scheduled,
        )
        yield str(seed), cfg


def execute(path, part, limit):
    study = get(path)
    current = signature()
    if study is None:
        if part != "train":
            raise ValueError("먼저 학습하세요.")
        study = dict(files=current, plan=PLAN, train={}, digests={}, sensors={})
    if study["files"] != current or study["plan"] != PLAN:
        raise ValueError("동결된 실행 환경과 다릅니다.")
    if part != "train":
        for label, cfg in design():
            if check(study["train"][label], cfg) != study["digests"]["train/" + label]:
                raise ValueError("changed training")
    study.setdefault(part, {})
    jobs = list(design() if part == "train" else testdesign(study, part))
    count = 0
    for label, cfg in jobs:
        if signature() != current:
            raise ValueError("code changed during study")
        tag = part + "/" + label
        key = study[part].get(label)
        if not key:
            if count >= limit:
                break
            key, proc = _start(cfg)
            study[part][label] = key
            put(path, study)
            print(tag, key, "running", flush=True)
            try:
                proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    stop(key)
                proc.wait()
                raise
            count += 1
        values = check(key, cfg)
        if tag in study["digests"] and values != study["digests"][tag]:
            raise ValueError("record changed")
        study["digests"][tag] = values
        put(path, study)
        print(
            tag,
            key,
            "verified",
            get(folder_for(key) / "result.json").get("successes", ""),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=["plan", "train", "primary", "stress", "faults", "factorial", "camera"],
    )
    p.add_argument("--name", default="domain")
    p.add_argument("--limit", type=int, choices=range(1, 11), default=10)
    opt = p.parse_args()
    if opt.phase == "plan":
        print(PLAN)
        return
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", opt.name):
        p.error("invalid name")
    if not opt.name.startswith("domain"):
        p.error("study name must start with domain")
    path = BOOK.with_name(opt.name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(path, opt.phase, opt.limit)


if __name__ == "__main__":
    main()
