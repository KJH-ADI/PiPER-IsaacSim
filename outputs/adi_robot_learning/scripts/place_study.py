"""Finite 2×2 randomized-placement study. Launch serially, never retune on test."""

import argparse
import fcntl
import hashlib
import re
from records import ROOT, RUNS, get, put
from runner import launch, stop, folder_for, validated

PLAN = get(ROOT / "configs/place_study.json")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def study_hashes():
    files = [
        p
        for folder in ("training", "evaluation", "simulation")
        for p in (ROOT / folder).glob("*.py")
    ]
    files.extend(
        ROOT / x
        for x in (
            "runner.py",
            "records.py",
            "configs/default.json",
            "configs/place_study.json",
            "scripts/kit.sh",
            "scripts/place_study.py",
        )
    )
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def design():
    # Rotate the four cells to reduce confounding with time of day and GPU temperature.
    conditions = PLAN["labels"]
    for index, seed in enumerate(PLAN["seeds"]):
        start = index % len(conditions)
        for label in conditions[start:] + conditions[:start]:
            yield (
                f"{seed}-{label}",
                dict(
                    mode="train",
                    task="place",
                    place_version=PLAN["version"],
                    seed=seed,
                    randomization=label,
                    **PLAN["train"],
                ),
            )


def verified(key, config, hashes):
    folder = folder_for(key)
    state = get(folder / "state.json")
    if state["status"] != "completed":
        raise RuntimeError(f"{key} 상태 {state['status']} · {state['error']}")
    if validated(config) != get(folder / "config.json"):
        raise ValueError(f"{key} 설정 불일치")
    observed = get(folder / "versions.json")["sha256"]
    if any(observed.get(p) != v for p, v in hashes.items()):
        raise ValueError(f"{key} 실행 파일 불일치")
    result = get(folder / "result.json")
    if result["evaluation"] != f"piper-place-v{PLAN['version']}":
        raise ValueError("판정 버전 불일치")
    train = config["mode"] == "train"
    expected = config["envs"] * (1 if train else config["batches"])
    if result["episodes"] != expected or result["split"] != (
        "development" if train else "test"
    ):
        raise ValueError(f"{key} 표본 수 또는 평가 구분 불일치")
    if train:
        if result["training_episodes"] != config["envs"] * config["iterations"]:
            raise ValueError("훈련 예산 불일치")
        return digest(folder / "best.pt")
    if result["policy_sha256"] != digest(folder_for(config["source"]) / "best.pt"):
        raise ValueError("평가 모델 변경 감지")
    return result["poses_sha256"]


def execute(manifest, mode, cap=20):
    hashes = study_hashes()
    study = get(manifest)
    if study is None:
        if mode != "train":
            raise ValueError("먼저 훈련을 완료하세요.")
        study = dict(plan=PLAN, files=hashes, train={}, models={}, test={}, poses=None)
        put(manifest, study)
    if study["plan"] != PLAN or hashes != study["files"]:
        raise ValueError(
            "동결된 설정이나 실행 코드가 변경되었습니다. 별도 연구로 분리하세요."
        )
    if mode == "test":
        for tag, source in design():
            key = study["train"].get(tag)
            if not key or verified(key, source, hashes) != study["models"].get(tag):
                raise ValueError(f"{tag} 훈련 기록과 모델 서명을 확인하세요.")
    count = 0
    for tag, cfg in design():
        if mode == "test":
            cfg = dict(
                mode="evaluate",
                source=study["train"][tag],
                suite="all" if cfg["randomization"] == "xy_yaw" else "policy",
                **PLAN["test"],
            )
        key = study[mode].get(tag)
        if not key:
            if count >= cap:
                break
            key, proc = launch(cfg)
            study[mode][tag] = key
            put(manifest, study)
            print(f"{tag} {mode} {key}", flush=True)
            try:
                proc.wait()
            except KeyboardInterrupt:
                try:
                    if proc.poll() is None:
                        stop(key)
                finally:
                    proc.wait()
                raise
            count += 1
        signature = verified(key, cfg, hashes)
        if mode == "train":
            if study["models"].setdefault(tag, signature) != signature:
                raise ValueError("모델 서명 불일치")
        else:
            if study["poses"] and study["poses"] != signature:
                raise ValueError("시험 자세 불일치")
            study["poses"] = signature
        put(manifest, study)
        result = get(folder_for(key) / "result.json")
        print(
            f"{tag} {key} {result['successes']}/{result['episodes']} step {result['checkpoint_iteration']}",
            flush=True,
        )
    print(f"{mode} {len(study[mode])} / {len(list(design()))} · {manifest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test", "plan"))
    parser.add_argument("--name", default="level3")
    parser.add_argument("--limit", type=int, choices=range(1, 21), default=20)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.name):
        parser.error("연구 이름을 확인하세요.")
    if args.mode == "plan":
        print(PLAN)
        print(" → ".join(label for label, _ in design()))
        return
    base = RUNS / "studies"
    base.mkdir(parents=True, exist_ok=True)
    with (base / (args.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(base / (args.name + ".json"), args.mode, args.limit)


if __name__ == "__main__":
    main()
