"""Show a disclosed development failure with its matched full model, at half speed."""

import argparse
import tempfile
from pathlib import Path
from records import ROOT, RUNS, get, put
from .place_movies import (
    GALLERY,
    Canvas,
    WHITE,
    INK,
    GRAY,
    LIGHT,
    GREEN,
    RED,
    PALE,
    STEPS,
    pose,
    observed,
    timeline,
    transcode,
    verify_movie,
    check_frames,
)

SEED = 42
ID = 8
TAGS = ("xy", "xy_yaw")
MANIFEST = GALLERY / "release.json"


def plan():
    book = get(RUNS / "studies/level3.json")
    sources = [book["train"][f"{SEED}-{m}"] for m in TAGS]
    actual = [get(RUNS / key / "episodes.json") for key in sources]
    if (
        next(j for j, r in enumerate(actual[0]) if not r["stable"]) != ID
        or not actual[1][ID]["success"]
    ):
        raise ValueError(
            "This demonstration requires the original development records."
        )
    return dict(
        seed=SEED,
        split="development",
        index=ID,
        sources=sources,
        chosen_after_review=True,
    )


def render():
    from .benchmark import run

    schedule = plan()
    GALLERY.mkdir(exist_ok=True)
    data = get(MANIFEST, dict(**schedule, videos=[]))
    if schedule != {k: data.get(k) for k in schedule}:
        raise ValueError("prior plan differs")
    for j, key in enumerate(schedule["sources"]):
        if j < len(data["videos"]):
            if get(RUNS / data["videos"][j] / "state.json")["status"] != "completed":
                raise ValueError("previous render not complete")
            continue
        data["videos"].append(run(mode="render", source=key, replay_index=ID))
        put(MANIFEST, data)


def panel(clips, i):
    a = Canvas(1920, 1080)
    a.panel(0, 0, 1920, 86, WHITE, 0)
    a.label(30, 42, "손을 연 뒤에도 남은 접촉", 34, INK, True)
    a.label(626, 42, pose(clips[0]), 23, GRAY, False, "l", 660)
    a.label(1885, 42, "개발 #8   ·   시드 42   ·   0.5배속", 22, GREEN, True, "r")
    for j, c in enumerate(clips):
        x = 24 + 948 * j
        a.panel(x, 106, 924, 894)
        a.label(x + 26, 148, ("위치만 학습", "위치와 방향 학습")[j], 29, INK, True)
        target = 48 * c["episode"]["actions"]["align_yaw"]
        a.label(x + 898, 148, f"접근 목표 회전   {target:+.1f}°", 25, GRAY, True, "r")
        z, g, left, right = observed(c, i)
        for k, (name, value) in enumerate(
            [
                ("큐브 중심 높이", f"{z:.1f} mm"),
                ("그리퍼 간격", f"{g:.1f} mm"),
                ("양쪽 중 작은 힘", f"{min(left, right):.2f} N"),
            ]
        ):
            anchor = x + 36 + k * 296
            a.label(anchor, 827, name, 20, GRAY)
            a.label(anchor, 873, value, 31, INK, True)
            if k:
                a.line(anchor - 24, 820, anchor - 24, 890, LIGHT, 2)
        if i < 144:
            text = "큐브의 기준 면과 손가락 방향을 비교하세요."
            col = GRAY
        elif i < 432:
            text = f"파지 직후의 간격   {observed(c, 144)[1]:.2f} mm"
            col = GRAY
        elif i < 480:
            text = "손가락을 벌리는 중"
            col = GRAY
        elif left > 0.02 and right > 0.02:
            text = (
                "양쪽 접촉 지속" if z < 50 else "양쪽 접촉 지속   ·   큐브가 다시 들림"
            )
            col = RED
        elif left < 0.02 and right < 0.02:
            text = "양쪽 접촉 해제   ·   큐브가 트레이에 남음"
            col = GREEN
        else:
            text = "한쪽 손가락에 접촉력 감지"
            col = GRAY
        a.panel(x + 24, 917, 876, 63, PALE, 10)
        a.label(x + 42, 947, text, 24, col, True)
    a.label(30, 1042, "시뮬레이션", 21, GRAY, True)
    a.label(258, 1042, STEPS[min(13, i // 48)], 23, INK, True)
    timeline(a, 416, 1042, 1190, i)
    a.label(1887, 1042, f"{i / 120:.2f}  /  5.60 초", 23, INK, True, "r")
    return a


def compose():
    import numpy as np

    data = get(MANIFEST)
    if not data or any(data[k] != v for k, v in plan().items()):
        raise ValueError("verify the development examples first")
    clips = [
        check_frames(k, v, ID)
        for k, v in zip(data["sources"], data["videos"], strict=True)
    ]
    if not np.array_equal(clips[0]["spawn"], clips[1]["spawn"]):
        raise ValueError("different cube")
    target = GALLERY / "release.mp4"
    if target.exists():
        raise FileExistsError("original clip already exists")
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        output = Path(tmp) / target.name
        transcode(output, clips, 1, 1, diagnostic=panel)
        report = verify_movie(output, (1920, 1080), 85, half=True)
        output.replace(target)
    put(
        ROOT / "research/placement_release.json",
        dict(
            **data,
            video=report,
            values=[[observed(c, t) for t in (144, 480, 672)] for c in clips],
        ),
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "render", "compose"])
    act = p.parse_args().action
    if act == "plan":
        print(plan())
    elif act == "render":
        render()
    else:
        compose()
