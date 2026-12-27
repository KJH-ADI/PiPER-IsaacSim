"""Allowlisted user-facing simulation options. No shell or path input."""

import math
from records import ROOT, get

from runner import folder_for
from scripts.place_study import digest

VERSION = get(ROOT / "configs/domain.json")["version"]
BASE = dict(
    action="train",
    variant="mixed",
    envs=128,
    iterations=65,
    seed=42,
    lr=0.003,
    profile="standard",
    source="",
    batches=1,
)
TASKS = {
    "pilot": "기하 제어 파지 실패 점검",
    "compare": "물성 PPO와 기하 제어 비교",
    "guard": "두 제어의 파지 중단 점검",
    "train": "물성 무작위 PPO 학습",
    "resume": "물성 무작위 PPO 이어 학습",
}


def checked_file(key, name):
    folder = folder_for(key)
    f = folder / name
    if (
        not f.is_file()
        or f.is_symlink()
        or get(folder / "state.json", {}).get("mode") != "domain"
    ):
        raise ValueError("물성 실험의 저장 파일이 필요합니다.")
    return f


def validate(raw):
    if not isinstance(raw, dict) or set(raw) - set(BASE):
        raise ValueError("알 수 없는 실험 설정입니다.")
    c = BASE | raw
    action = c["action"]
    if type(action) != str or action not in TASKS:
        raise ValueError("지원하지 않는 물성 실험입니다.")
    if action in ("compare", "guard"):
        arms = [arm(), arm(c["source"], "ppo")]
    elif action == "resume":
        path = checked_file(c["source"], "last.pt")
        prior = get(path.parent / "config.json")
        if prior.get("version") != VERSION or prior.get("action") not in (
            "resume",
            "train",
        ):
            raise ValueError("이전 물성 학습을 선택하세요.")
        for key in ("seed", "envs", "lr", "profile", "variant"):
            c[key] = prior.get(key, BASE[key])
        c["source_sha256"] = digest(path)
    elif c["source"] != "":
        raise ValueError("불필요한 원본 실험 ID입니다.")
    for name, low, high in [
        ("seed", 0, 999999),
        ("batches", 1, 8),
        ("iterations", 1, 100),
        ("envs", 16, 128),
    ]:
        v = c[name]
        if type(v) != int or not low <= v <= high:
            raise ValueError(f"{name}은 {low}~{high} 사이의 정수입니다.")
    if c["envs"] not in (16, 32, 64, 128) or c["profile"] not in ("standard", "stress"):
        raise ValueError("병렬 개수 또는 물성 조건을 확인하세요.")
    if (
        type(c["lr"]) not in (float, int)
        or not math.isfinite(c["lr"])
        or not 0.0001 <= c["lr"] <= 0.01
    ):
        raise ValueError("학습률은 0.0001~0.01 이내입니다.")
    if c["variant"] not in ("mixed", "nominal"):
        raise ValueError("학습 종류를 확인하세요.")
    split = "train"
    if action in ("pilot", "compare", "guard"):
        if action == "pilot":
            arms = [arm()]
        diagnostic = action != "compare"
        if diagnostic:
            c["batches"] = 1
        c["schedule"] = schedule(arms, c["batches"], diagnostic)
        c["iterations"] = len(c["schedule"])
        split = "guard" if diagnostic else "probe"
    return c | dict(
        goal=TASKS[action], task="domain", mode="domain", split=split, version=VERSION
    )


def arm(key="", method="geometry", batch=0, fault="none", guard=True):
    spec = dict(
        method=method,
        source=key,
        batch=batch,
        fault=fault,
        guard=guard,
        seed=None,
        sha256=None,
    )
    if method == "geometry":
        return spec
    source = folder_for(key)
    previous = get(source / "config.json", {})
    state = get(source / "state.json", {})
    if state.get("status") != "completed":
        raise ValueError("완료된 학습을 선택하세요.")
    filename = "initial.pt" if method == "initial" else "best.pt"
    if method == "legacy":
        path = source / filename
        if (
            previous.get("task") != "place"
            or previous.get("place_version") != 3
            or not path.is_file()
            or path.is_symlink()
        ):
            raise ValueError("이전 이송 모델을 확인하세요.")
    else:
        path = checked_file(key, filename)
        if previous.get("version") != VERSION or previous.get("action") not in (
            "train",
            "resume",
        ):
            raise ValueError("완료된 물성 학습 ID가 필요합니다.")
        if method == "ppo" and previous.get("variant") == "nominal":
            spec["method"] = "nominal"
    value = digest(path)
    if method not in ("legacy", "initial") and value != get(
        source / "result.json", {}
    ).get("policy_sha256"):
        raise ValueError("모델 해시가 일치하지 않습니다.")
    return spec | dict(seed=previous["seed"], sha256=value)


def schedule(arms, batches, diagnostic=False):
    result = []
    for batch in range(batches):
        off = batch % len(arms)
        for fault in (
            ("none", "miss", "short", "lift_slip", "slip", "lower_slip")
            if diagnostic
            else ("none",)
        ):
            for item in arms[off:] + arms[:off]:
                for enabled in (True, False) if diagnostic else (True,):
                    result.append(item | dict(batch=batch, fault=fault, guard=enabled))
    return result
