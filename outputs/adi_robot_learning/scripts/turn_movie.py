"""Create a read-only extract to replay two matched full-circle examples in the existing renderer."""

import argparse
from datetime import datetime
from pathlib import Path
import tempfile
import uuid

from records import ROOT, get, put
from runner import folder_for
from .place_study import digest
from .place_movies import (
    GALLERY,
    Canvas,
    INK,
    PALE,
    GREEN,
    GRAY,
    RED,
    WHITE,
    LIGHT,
    STEPS,
    observed,
    timeline,
    check_frames,
    transcode,
    verify_movie,
)

MANIFEST = GALLERY / "turn.json"
ROWS = (5, 14)
LABELS = ("raw", "xy_yaw")


def evidence():
    import numpy as np
    import csv

    report = get(ROOT / "research/placement_turn.json")
    origin = folder_for(report["id"])
    if (
        not report["verified"]
        or report["totals"] != get(origin / "audit.json")["totals"]
    ):
        raise ValueError("verify full-turn run first")
    trials = []
    arrays = []
    with (ROOT / "research/placement_turn.csv").open(encoding="utf-8-sig") as stream:
        checks = {
            v["condition"]: v
            for v in csv.DictReader(stream)
            if v["batch"] == "0" and v["seed"] == "42"
        }
    for label in LABELS:
        name = origin / ("turn_0_42_" + label)
        data, trace = name.with_suffix(".json"), name.with_suffix(".npz")
        if (
            digest(trace) != checks[label]["trace_sha256"]
            or digest(data) != checks[label]["result_sha256"]
        ):
            raise ValueError("source changed")
        trials.append(get(data))
        with np.load(trace, allow_pickle=False) as z:
            arrays.append(
                {
                    k: z[k]
                    for k in (
                        "states",
                        "velocity",
                        "force_n",
                        "spawns",
                        "actions",
                        "initial_input",
                    )
                }
            )
    if not np.array_equal(arrays[0]["spawns"], arrays[1]["spawns"]):
        raise ValueError("unpaired")
    chosen = [
        next(i for i, (x, y) in enumerate(zip(*trials)) if x[f] != y[f])
        for f in ("outcome", "stable")
    ]
    if tuple(chosen) != ROWS:
        raise ValueError("different examples")
    ep = [
        dict(trials[j][i], source_index=i, angle_mode=LABELS[j], index=n * 2 + j)
        for n, i in enumerate(ROWS)
        for j in (0, 1)
    ]
    archive = {}
    for k in arrays[0]:
        axis = int(k in ("states", "velocity", "force_n"))
        archive[k] = np.stack(
            [np.take(a[k], i, axis=axis) for i in ROWS for a in arrays], axis=axis
        )
    return (
        dict(
            origin=origin.name,
            seed=42,
            split="turn",
            indices=list(ROWS),
            chosen_after_review=True,
        ),
        ep,
        archive,
    )


def prepare():
    import numpy as np

    meta, ep, archive = evidence()
    if MANIFEST.exists():
        validate()
        return
    key = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    # Renderer input only, no state.json and no new physical episode or checkpoint.
    folder = folder_for(key)
    folder.mkdir()
    put(folder / "derivation.json", meta)
    put(
        folder / "config.json",
        dict(task="place", place_version=3, source=meta["origin"], replay_only=True),
    )
    put(
        folder / "result.json",
        dict(
            task="place",
            split="probe",
            episodes=len(ep),
            replay_only=True,
            source=meta["origin"],
        ),
    )
    put(folder / "episodes.json", ep)
    np.savez_compressed(
        folder / "replay.npz", hz=120, task="place", version="piper-place-v3", **archive
    )
    put(
        MANIFEST,
        dict(
            **meta, extract=key, videos=[], trace_sha256=digest(folder / "replay.npz")
        ),
    )
    validate()


def validate():
    import numpy as np

    book = get(MANIFEST)
    meta, ep, archive = evidence()
    folder = folder_for(book["extract"])
    if (
        get(folder / "episodes.json") != ep
        or get(folder / "derivation.json") != meta
        or any(book[k] != v for k, v in meta.items())
    ):
        raise ValueError("wrong episode source")
    if digest(folder / "replay.npz") != book["trace_sha256"]:
        raise ValueError("extract changed")
    with np.load(folder / "replay.npz", allow_pickle=False) as z:
        if not all(np.array_equal(z[k], v) for k, v in archive.items()):
            raise ValueError("different sampled data")
    return book


def render():
    from .benchmark import run

    book = get(MANIFEST)
    for i in range(2 * len(ROWS)):
        if i < len(book["videos"]):
            if (
                get(folder_for(book["videos"][i]) / "state.json")["status"]
                != "completed"
            ):
                raise ValueError("previous unfinished render")
            continue
        book["videos"].append(
            run(mode="render", source=book["extract"], replay_index=i)
        )
        put(MANIFEST, book)


def panel(clips, i):
    from .place_movies import status

    initial = clips[0]["episode"]
    index = initial["source_index"]
    angle = initial["yaw_deg"]
    a = Canvas(1920, 1080)
    a.panel(0, 0, 1920, 86, WHITE, 0)
    a.label(32, 42, "PiPER   /   360° 회전과 큐브 대칭", 34, INK, True)
    a.label(666, 42, f"배치 #{index}    ·    실제 회전 {angle:+.2f}°", 26, GRAY, True)
    a.label(1884, 42, "동일한 PPO   ·   시드 42   ·   0.5배속", 22, GREEN, True, "r")
    for j, c in enumerate(clips):
        row = c["episode"]
        x = 24 + 948 * j
        a.panel(x, 106, 924, 894)
        inp = angle if j == 0 else (angle + 45) % 90 - 45
        target = row["actions"]["align_yaw"] * 48
        a.label(
            x + 28,
            148,
            ("원래 각도", "90° 대칭 적용")[j] + f"    {inp:+.2f}°",
            29,
            INK if j == 0 else GREEN,
            True,
        )
        a.label(x + 895, 148, f"손목 목표   {target:+.2f}°", 25, GRAY, True, "r")
        z, g, left, right = observed(c, i)
        for k, (name, value) in enumerate(
            [
                ("큐브 중심 높이", f"{z:.1f} mm"),
                ("그리퍼 간격", f"{g:.1f} mm"),
                ("양쪽 중 작은 힘", f"{min(left, right):.2f} N"),
            ]
        ):
            pos = x + 36 + 296 * k
            a.label(pos, 827, name, 20, GRAY)
            a.label(pos, 873, value, 31, INK, True)
            if k:
                a.line(pos - 24, 820, pos - 24, 890, LIGHT, 2)
        a.panel(x + 24, 917, 876, 63, PALE, 10)
        if i < 144:
            a.label(
                x + 45,
                947,
                "첫 관측    ·    "
                + ("측정값 그대로" if j == 0 else "가장 가까운 면을 기준으로 회전"),
                24,
                GRAY,
                True,
            )
        elif i < 480:
            gap = observed(c, 144)[1]
            force = min(observed(c, 144)[2:])
            detail = "양쪽 접촉" if force > 0.02 else "양쪽 접촉 없음"
            a.label(
                x + 45,
                947,
                f"1.2초    ·    {detail}    ·    간격 {gap:.2f} mm",
                24,
                GRAY,
                True,
            )
        else:
            outcome, col = status(c)
            a.label(x + 45, 947, f"전체 판정    {outcome}", 24, col, True)
            done = row["stable"]
            a.label(
                x + 876,
                947,
                "최종 정착    " + ("예" if done else "아니요"),
                24,
                GREEN if done else RED,
                True,
                "r",
            )
    a.label(
        31,
        1042,
        "시뮬레이션   " + ("1 / 2" if index == ROWS[0] else "2 / 2"),
        21,
        GRAY,
        True,
    )
    a.label(258, 1042, STEPS[min(13, i // 48)], 23, INK, True)
    timeline(a, 416, 1042, 1190, i)
    a.label(1887, 1042, f"{i / 120:.2f}  /  5.60 초", 23, INK, True, "r")
    return a


def compose():
    from imageio_ffmpeg import get_ffmpeg_exe
    import subprocess

    data = validate()
    if len(data["videos"]) != 4:
        raise ValueError("render the four sources first")
    clips = [check_frames(data["extract"], v, i) for i, v in enumerate(data["videos"])]
    target = GALLERY / "turn.mp4"
    if target.exists():
        raise FileExistsError("keep the previous clip")
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        tmp = Path(tmp)
        sources = []
        for j in range(2):
            name = tmp / f"case{j}.mp4"
            transcode(name, clips[j * 2 : j * 2 + 2], 1, 1, diagnostic=panel)
            verify_movie(name, (1920, 1080), 85, half=True)
            sources.append("file '" + name.name + "'\n")
        listing = tmp / "clips.txt"
        listing.write_text("".join(sources))
        movie = tmp / target.name
        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-f",
                "concat",
                "-i",
                str(listing),
                "-an",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
            timeout=90,
        )
        report = verify_movie(movie, (1920, 1080), 170, half=True)
        movie.replace(target)
    put(
        ROOT / "research/placement_turn_video.json",
        dict(
            **data,
            video=report,
            values=[[observed(c, t) for t in (144, 480, 672)] for c in clips],
        ),
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "render", "compose", "check"))
    mode = p.parse_args().stage
    if mode == "prepare":
        prepare()
    elif mode == "render":
        render()
    elif mode == "compose":
        compose()
    else:
        data = validate()
        if len(data["videos"]) != 4:
            raise ValueError("missing render")
        for i, v in enumerate(data["videos"]):
            check_frames(data["extract"], v, i)
        assert (
            verify_movie(GALLERY / "turn.mp4", (1920, 1080), 170, half=True)
            == get(ROOT / "research/placement_turn_video.json")["video"]
        )
        print("All full-turn replay samples and encoded frames verified.")
