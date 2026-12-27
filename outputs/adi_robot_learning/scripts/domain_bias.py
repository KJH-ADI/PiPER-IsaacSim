"""Supplemental matched observation errors. Never modify the original views or physics."""

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import time
from uuid import uuid4
from records import ROOT, RUNS, get, put
from runner import folder_for, stop, getlock
from domain import study
from domain.config import validate, arm
from domain.launch import _start
from scripts.domain_camera import check as camera_check
from scripts.place_study import digest

PLAN = dict(
    millimetres=[0, 10, 25],
    direction_seed=261226,
    seeds=study.PLAN["camera"],
    models=study.PLAN["seeds"],
)
BOOK = RUNS / "studies/domain_bias.json"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signature(book):
    return dict(
        plan=PLAN,
        camera=book["sensors"],
        train=book["train"],
        files=study.signature()
        | {
            f: digest(ROOT / f)
            for f in ("scripts/domain_bias.py", "research/level4_bias.md")
        },
    )


def observations(source, seed, level):
    import numpy as np
    from domain.cases import evaluation_data

    with np.load(source / "measurements.npz", allow_pickle=False) as raw:
        truth = raw["cases"]
        obs = raw["observations"]
    expected = evaluation_data(
        dict(seed=seed, envs=128, profile="standard", split="vision")
    )
    require(np.array_equal(truth, expected), "mismatched scene")
    rng = np.random.default_rng(np.random.SeedSequence([PLAN["direction_seed"], seed]))
    phi = np.repeat(rng.uniform(-np.pi, np.pi, len(truth) // 2), 2)
    delta = np.stack((np.cos(phi), np.sin(phi)), axis=1) * level * 0.001
    measured = obs.copy()
    measured[:, 4:6] += delta
    require(
        np.allclose(
            np.linalg.norm(measured[:, 4:6] - obs[:, 4:6], axis=1),
            level * 0.001,
            atol=1e-8,
        ),
        "bias injection",
    )
    require(
        np.array_equal(measured[:, [0, 1, 2, 3, 6]], obs[:, [0, 1, 2, 3, 6]]),
        "unexpected change",
    )
    return dict(cases=truth, observations=measured, bias_m=delta)


def derived(source_key, seed, level):
    """Write only a new, clearly marked CPU derivation with its own run ID."""
    import numpy as np

    source = folder_for(source_key)
    obs = observations(source, seed, level)
    started = time.time()
    now = datetime.now().astimezone()
    key = now.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
    folder = folder_for(key)
    folder.mkdir()
    cfg = dict(
        mode="domain_media",
        action="offset",
        goal="가상 깊이의 초기 XY에 위치 오차 추가",
        seed=seed,
        source=source_key,
        bias_mm=level,
        direction_seed=PLAN["direction_seed"],
    )
    put(folder / "config.json", cfg)
    np.savez_compressed(folder / "measurements.npz", **obs)
    put(
        folder / "result.json",
        dict(
            derived=True,
            source=source_key,
            scene_count=128,
            bias_mm=level,
            source_sha256=digest(source / "measurements.npz"),
            sha256=digest(folder / "measurements.npz"),
        ),
    )
    put(
        folder / "state.json",
        dict(
            id=key,
            mode=cfg["mode"],
            status="completed",
            created=now.isoformat(timespec="seconds"),
            start=started,
            end=time.time(),
            error="",
        ),
    )
    return key


def verify_obs(key, source_key, seed, level):
    import numpy as np

    source = folder_for(source_key)
    d = folder_for(key)
    req = observations(source, seed, level)
    result = get(d / "result.json")
    require(
        result["source"] == source_key
        and result["bias_mm"] == level
        and result["derived"]
        and result["source_sha256"] == digest(source / "measurements.npz")
        and result["sha256"] == digest(d / "measurements.npz"),
        "modified derivation",
    )
    with np.load(d / "measurements.npz", allow_pickle=False) as f:
        for k, value in req.items():
            require(np.array_equal(f[k], value), "changed bias " + k)
    return result["sha256"]


def prepare(base, book):
    lock = getlock()
    if lock is None:
        raise ValueError("finish running simulation first")
    with lock:
        for seed in PLAN["seeds"]:
            source = base["sensors"][str(seed)]
            for level in PLAN["millimetres"]:
                name = f"{seed}-{level}"
                if name not in book["derived"]:
                    key = derived(source, seed, level)
                    check = verify_obs(key, source, seed, level)
                    book["derived"][name] = dict(id=key, sha256=check)
                    put(BOOK, book)
                    print(name, key, "derived")
                else:
                    v = book["derived"][name]
                    require(
                        verify_obs(v["id"], source, seed, level) == v["sha256"],
                        "changed observation",
                    )
    return book


def jobs(base, book):
    arms = [arm()] + [arm(base["train"][f"{s}-mixed"], "ppo") for s in PLAN["models"]]
    for i, seed in enumerate(PLAN["seeds"]):
        for j, level in enumerate(PLAN["millimetres"][:: (1 if i == 0 else -1)]):
            name = f"{seed}-{level}"
            src = book["derived"][name]
            fn = folder_for(src["id"]) / "measurements.npz"
            require(
                not fn.is_symlink() and src["sha256"] == digest(fn), "unexpected input"
            )
            pivot = (i * 3 + j) % 6
            schedule = [
                item | dict(guard=flag, vision=True)
                for item in arms[pivot:] + arms[:pivot]
                for flag in ((True, False) if i == 0 else (False, True))
            ]
            request = validate(
                dict(action="pilot", envs=128, profile="standard", seed=seed)
            )
            request.update(
                goal=f"초기 위치 오차 {level} mm에서 파지 중단",
                action="benchmark",
                study="bias",
                split="vision",
                iterations=len(schedule),
                schedule=schedule,
                camera_id=src["id"],
                camera_hash=src["sha256"],
                sensor_origin=base["sensors"][str(seed)],
                bias_mm=level,
            )
            yield name, request


def check_job(book, name, key, request):
    ref = study.check(key, request)
    require(book["digests"].get(name, ref) == ref, "changed simulation")
    return ref


def run(base, book):
    for name, cfg in jobs(base, book):
        require(book["signature"] == signature(base), "experiment design changed")
        key = book["jobs"].get(name)
        if not key:
            key, process = _start(cfg)
            book["jobs"][name] = key
            put(BOOK, book)
            print(name, key, "running", flush=True)
            try:
                process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    stop(key)
                process.wait()
                raise
        book["digests"][name] = check_job(book, name, key, cfg)
        put(BOOK, book)
        print(name, key, "checked", flush=True)


def statistics(base, book, quick=False):
    import numpy as np
    from domain.audit import audit

    rows = []
    details = []
    inspected = 0
    wall = 0
    cols = [
        "grasp",
        "lift",
        "transfer_started",
        "preblocked",
        "empty_start",
        "aborted",
        "drop",
        "collision",
        "stable",
        "success",
        "abort_tick",
        "abort",
    ]
    controls = defaultdict(list)
    examples = {}
    for name, cfg in jobs(base, book):
        seed = cfg["seed"]
        level = cfg["bias_mm"]
        source = cfg["sensor_origin"]
        key = book["jobs"][name]
        require(
            verify_obs(cfg["camera_id"], source, seed, level) == cfg["camera_hash"],
            "inconsistent position error",
        )
        require(
            check_job(book, name, key, cfg) == book["digests"][name], "missing digest"
        )
        d = folder_for(key)
        saved = get(d / "audit.json")
        st = get(d / "state.json")
        wall += st["end"] - st["start"]
        if not quick:
            require(audit(d) == saved, "CPU recheck failed")
        groups = get(d / "result.json")["groups"]
        for n, (g, ref) in enumerate(zip(groups, saved["groups"])):
            path = d / (g["stem"] + ".npz")
            require(ref["sha256"] == digest(path), "changed trajectory")
            require(
                g["vision"] and g["fault"] == "none" and g["episodes"] == 128,
                "unexpected injection",
            )
            with np.load(path, allow_pickle=False) as blob:
                data = {k: blob[k] for k in cols}
                data["drift_mm"] = np.array(ref["drift_mm"])
            for method in [g["method"], "all"]:
                controls[level, method, g["guard"]].append(data)
            inspected += len(data["success"])
            for i in range(len(data["success"])):
                line = {
                    k: (float(val[i]) if k == "drift_mm" else int(val[i]))
                    for k, val in data.items()
                }
                details.append(
                    dict(
                        id=key,
                        group=n,
                        index=i,
                        scene_seed=seed,
                        model_seed=g["seed"],
                        method=g["method"],
                        guard=int(g["guard"]),
                        bias_mm=level,
                        **line,
                    )
                )
                if (
                    not line["grasp"]
                    and g["guard"]
                    and g["seed"] == 42
                    and str(level) not in examples
                ):
                    examples[str(level)] = dict(id=key, group=n, index=i)
    require(inspected == 9216, "incomplete intervention")
    for level in PLAN["millimetres"]:
        for method in ("geometry", "ppo", "all"):

            def block(enabled):
                v = controls[level, method, enabled]
                return {k: np.concatenate([x[k] for x in v]) for k in v[0]}

            on, off = block(True), block(False)
            line = dict(
                bias_mm=level, method=method, each=on["success"].size, base_scenes=128
            )
            for tag, x in [("on", on), ("off", off)]:
                missed = ~x["grasp"]
                failed_lift = ~x["lift"]
                for key in [
                    "success",
                    "grasp",
                    "lift",
                    "aborted",
                    "preblocked",
                    "transfer_started",
                    "empty_start",
                    "drop",
                    "collision",
                    "stable",
                ]:
                    line[tag + "_" + key] = int(x[key].sum())
                line[tag + "_unconfirmed"] = int(missed.sum())
                line[tag + "_start_if_unconfirmed"] = int(
                    (missed & x["transfer_started"]).sum()
                )
                line[tag + "_start_if_no_lift"] = int(
                    (failed_lift & x["transfer_started"]).sum()
                )
                line[tag + "_after_block"] = int(
                    (x["preblocked"] & x["transfer_started"]).sum()
                )
                line[tag + "_lost_after_start"] = int(
                    (x["transfer_started"] & x["aborted"]).sum()
                )
            line.update(
                max_drift_mm=float(on["drift_mm"].max()),
                off_success_on_stop=int((off["success"] & on["aborted"]).sum()),
                both_missed=int((~off["grasp"] & ~on["grasp"]).sum()),
                only_off_missed=int((~off["grasp"] & on["grasp"]).sum()),
                only_on_missed=int((off["grasp"] & ~on["grasp"]).sum()),
            )
            rows.append(line)
    report = dict(
        verified=True,
        plan=PLAN,
        episodes=inspected,
        wall_s=round(wall, 3),
        base_scenes=128,
        source=base["sensors"],
        runs=book["jobs"],
        examples=examples,
        results=rows,
    )
    return rows, details, report


def report(base, book, verify):
    from scripts.domain_report import written
    from tempfile import TemporaryDirectory
    from pathlib import Path

    rows, details, summary = statistics(base, book, quick=not verify)
    files = ROOT / "research"
    with TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        output = Path(tmp) if verify else files
        written(output, "bias", rows)
        written(output, "bias_cases", details)
        put(output / "domain_bias.json", summary)
        if verify:
            for path in output.iterdir():
                require(
                    digest(path) == digest(files / path.name), path.name + " changed"
                )
    for row in rows:
        if row["method"] == "all":
            print(row)
    print(len(details), "verified scenarios")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "run", "report", "verify"])
    args = p.parse_args()
    with BOOK.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = get(study.BOOK)
        require(
            base["plan"] == study.PLAN and base["files"] == study.signature(),
            "wrong base study",
        )
        camera_check(base)
        for label, cfg in study.design():
            require(
                study.check(base["train"][label], cfg)
                == base["digests"]["train/" + label],
                "changed source",
            )
        book = get(
            BOOK, dict(signature=signature(base), derived={}, jobs={}, digests={})
        )
        require(signature(base) == book["signature"], "frozen supplement changed")
        if args.phase == "prepare":
            prepare(base, book)
        elif args.phase == "run":
            run(base, book)
        else:
            report(base, book, args.phase == "verify")


if __name__ == "__main__":
    main()
