"""Reproduce two silent, time-synchronised comparisons from archived physics."""

import argparse
from functools import partial
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from records import ROOT, RUNS, get, put
from runner import folder_for
from perception.runner import replay_request, wait
from scripts.place_movies import (
    Canvas,
    GRAY,
    GREEN,
    BLUE,
    RED,
    INK,
    MINT,
    AMBER,
    LIGHT,
    GALLERY,
    timeline,
    verify_movie,
)
from scripts.place_study import digest

CASES = GALLERY / "domain_cases.json"
MANIFEST = GALLERY / "domain.json"
SIZE = (1920, 1080)
PALETTE = get(ROOT / "configs/domain.json")["palette"]
REASONS = dict(
    no_grasp="파지 미확인",
    lost_lift="인양 중 접촉 유실",
    low_lift="인양 높이 부족",
    lost_transfer="운반 중 접촉 유실",
    lost_lower="하강 중 접촉 유실",
)
RESULTS = dict(
    success="전 과정 성공",
    miss_grasp="파지 실패",
    no_lift="인양 실패",
    premature_drop="낙하",
    collision="외부 접촉",
    low_transfer="운반 기준 미달",
    off_target="상자 밖",
    release_height="높이 기준 미달",
    not_open="분리 지연",
    unstable="정착 실패",
    interlock="보호 중단",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def match(source, method, *, fault="none", guard=True, depth=False, model=42):
    groups = get(folder_for(source) / "result.json")["groups"]
    hits = [
        i
        for i, g in enumerate(groups)
        if g["method"] == method
        and g["seed"] == (model if method == "ppo" else None)
        and g["guard"] == guard
        and g["fault"] == fault
        and bool(g.get("vision", False)) == depth
    ]
    require(len(hits) == 1, (source, method, fault, guard, depth, hits))
    return hits[0]


def selected():
    # Illustrative, intentionally selected successes/failures. Never used as a score.
    base = get(RUNS / "studies/domain.json")
    compare = []
    for part, seed, index, title, note in [
        (
            "camera",
            311477,
            18,
            "같은 색 큐브와 상자",
            "상부 카메라의 깊이에서 초기 위치와 치수를 추정했다.",
        ),
        (
            "primary",
            730481,
            89,
            "상자 안에 멈췄지만 분리가 늦은 경우",
            "4.00초에 오른쪽 손가락과 접촉이 남았다. PPO의 전 과정 판정은 실패다.",
        ),
        (
            "stress",
            429830,
            19,
            "작은 큐브와 좁은 입구",
            "PPO가 손가락을 벌릴 때 상자에 닿았다. 조기 낙하와 외부 접촉은 별도로 기록한다.",
        ),
        (
            "stress",
            518260,
            102,
            "큰 큐브를 좁은 상자 안에 놓을 때",
            "기하 제어는 상자 접촉 기준을 넘었다. 같은 장면에서 학습 시드 7, 19, 73의 PPO가 성공했다.",
        ),
        (
            "stress",
            429830,
            24,
            "무거운 큐브와 높은 턱",
            "PPO는 파지했지만 운반 높이가 부족했다. 보호 기능이 수평 이동을 막았다.",
        ),
    ]:
        source = base[part][str(seed)]
        model = 19 if (seed, index) == (518260, 102) else 42
        groups = [
            match(source, m, depth=part == "camera", model=model)
            for m in ["geometry", "ppo"]
        ]
        compare.append(
            dict(
                title=title,
                note=note,
                source=source,
                index=index,
                groups=groups,
                model=model,
            )
        )
    guard = []
    source = base["faults"]["204813"]
    for fault, index, title, note in [
        (
            "miss",
            6,
            "손가락을 닫지 않은 경우",
            "파지를 확인하지 못하면 인양 전부터 움직임을 멈춘다. 오른쪽은 빈손으로 출발한다.",
        ),
        (
            "slip",
            0,
            "운반 중에 물체를 놓친 경우",
            "접촉이 끊기면 지령을 고정한다. 이미 떨어지기 시작한 큐브는 회수하지 못한다.",
        ),
    ]:
        groups = [match(source, "ppo", fault=fault, guard=k) for k in (True, False)]
        guard.append(
            dict(title=title, note=note, source=source, index=index, groups=groups)
        )
    bias = get(RUNS / "studies/domain_bias.json")["jobs"]["311477-25"]
    guard.insert(
        1,
        dict(
            title="카메라로 구한 중심에 25 mm 오차를 더했을 때",
            note="그리퍼는 정상적으로 닫혔지만 큐브를 비껴 잡았다. 양쪽 접촉이 확인되지 않아 왼쪽은 출발하지 않는다.",
            source=bias,
            index=3,
            groups=[match(bias, "ppo", guard=k, depth=True) for k in (True, False)],
        ),
    )
    return {"domain": compare, "interlock": guard}


def media_for(cases):
    for scenes in cases.values():
        for scene in scenes:
            for group in scene["groups"]:
                yield (scene["source"], group, scene["index"])


def entry(folder, request):
    return get(folder / "state.json", {}).get("status") == "completed" and (
        get(folder / "config.json", {})
        == dict(mode="domain_media", task="domain_media", **request)
        and get(folder / "audit.json", {}).get("verified")
    )


def render():
    GALLERY.mkdir(exist_ok=True, parents=True)
    cases = selected()
    book = get(CASES, dict(selected=cases, clips={}))
    require(book["selected"] == cases, "illustrations changed")
    for source, group, index in media_for(cases):
        request = replay_request(source, group, index)
        ref = f"{source}/{group}/{index}"
        key = book["clips"].get(ref)
        if not key:
            existing = [
                p.name
                for p in RUNS.glob("20??????-??????-??????")
                if p.is_dir() and not p.is_symlink() and entry(p, request)
            ]
            key = sorted(existing)[0] if existing else wait(request)
            book["clips"][ref] = key
            put(CASES, book)
        require(entry(folder_for(key), request), f"invalid replay {key}")
        print(ref, key, flush=True)


def clip(row, g, book):
    from perception.audit import audit
    import numpy as np

    src, j = row["source"], row["index"]
    name = book["clips"][f"{src}/{g}/{j}"]
    path = folder_for(name)
    require(
        entry(path, replay_request(src, g, j))
        and audit(path) == get(path / "audit.json"),
        "replay changed",
    )
    r = get(path / "result.json")
    with np.load(folder_for(src) / f"stage_{g:03}.npz", allow_pickle=False) as d:
        m = {
            k: d[k][j].item()
            for k in (
                "success",
                "stable",
                "empty_start",
                "transfer_started",
                "drop",
                "collision",
                "abort_tick",
                "tray_peak_n",
                "rim_margin_mm",
            )
        }
    require(
        m["success"] == (r["outcome"] == "success")
        and r["abort_tick"] == m["abort_tick"],
        "outcome changed",
    )
    return dict(key=name, folder=path, r=r, metrics=m, frames=get(path / "frames.json"))


def phase(k):
    for end, title in [
        (96, "접근"),
        (144, "파지"),
        (240, "인양"),
        (384, "운반"),
        (432, "하강"),
        (480, "분리"),
        (552, "후퇴"),
        (673, "정착 확인"),
    ]:
        if k < end:
            return title


def label(c, k, protect):
    r = c["r"]
    m = c["metrics"]
    tick = r["abort_tick"]
    if 0 <= tick <= k:
        return f"{REASONS[r['abort']]}   ·   {tick / 120:.3f}초 중단", AMBER
    if not r["guard"] and k >= 240:
        if m["empty_start"]:
            return "빈손으로 운반 시작", RED
        if k >= 296 and r["fault"] == "slip":
            return "접촉 유실 후에도 지령 계속", RED
    if k >= 480:
        return RESULTS[r["outcome"]], GREEN if m["success"] else RED
    return phase(k), (GRAY if protect else BLUE)


def panel(clips, k, *, row, no, count, kind):
    a = Canvas(*SIZE)
    interlock = kind == "interlock"
    d = clips[0]["r"]["scene"]
    size, width, depth, rim = [1000 * v for v in d[:4]]
    cube, box = [PALETTE[int(x)][0] for x in d[10:12]]
    series = "파지 보호" if interlock else "제어 비교"
    a.panel(36, 22, 212, 52, INK, 12)
    a.label(142, 47, f"{series}    {no} / {count}", 24, MINT, True, "m")
    a.label(278, 45, row["title"], 34, INK, True, max_width=1150)
    a.label(
        1882,
        46,
        f"가상 실험   ·   장면 #{row['index']}   ·   0.5배속",
        24,
        GRAY,
        False,
        "r",
    )
    params = (
        f"{cube} 큐브   {size:.1f} mm     /     회전 {math.degrees(d[6]):.1f}°     /     {1000 * d[7]:.1f} g     /     정지 마찰계수 {d[8]:.2f}"
        f"                      {box} 상자   내부 {width:.1f} × {depth:.1f} mm     /     턱 높이 {rim:.1f} mm"
    )
    a.label(40, 103, params, 25, GRAY, max_width=1820)
    names = (
        ["보호 켬   ·   PPO 42", "보호 끔   ·   PPO 42"]
        if interlock
        else ["기하 제어", f"무작위 학습 PPO   ·   시드 {row['model']}"]
    )
    for n, c in enumerate(clips):
        x = 36 + n * 948
        a.panel(x - 10, 136, 920, 744)
        a.label(x + 12, 162, names[n], 26, INK, True)
        text, shade = label(c, k, interlock)
        a.label(x + 888, 162, text, 25, shade, True, "r", 480)
        frame = c["frames"][k // 8]
        p = frame["states"]
        f = frame["force_n"]
        m = c["metrics"]
        a.label(x + 12, 818, f"큐브 중심 높이  {p[10] * 1000:.1f} mm", 23, GRAY)
        a.label(
            x + 439, 818, f"간격  {(p[6] - p[7]) * 1000:.1f} mm", 23, GRAY, False, "m"
        )
        a.label(
            x + 887,
            818,
            f"좌우 접촉  {f[0]:.2f}  /  {f[1]:.2f} N",
            23,
            GRAY,
            False,
            "r",
            324,
        )
        a.line(x + 12, 838, x + 885, 838, LIGHT, 1)
        details = []
        if interlock:
            details.extend(
                [
                    "운반 시작" if m["transfer_started"] else "운반 미시작",
                    "낙하 있음" if m["drop"] else "낙하 없음",
                ]
            )
        else:
            details.append(f"상자 접촉 최대 {m['tray_peak_n']:.2f} N")
        details.append("상자 안 정착" if m["stable"] else "미정착")
        a.label(
            x + 12,
            857,
            "최종 기록     " + "    ·    ".join(details),
            21,
            GRAY,
            False,
            max_width=700,
        )
        a.label(
            x + 887,
            857,
            "성공" if m["success"] else "실패",
            22,
            GREEN if m["success"] else RED,
            True,
            "r",
        )
    a.label(41, 924, row["note"], 29, INK, True, max_width=1810)
    a.label(41, 991, f"{k / 120:4.2f} / 5.60 초", 24, INK, True)
    timeline(a, 265, 991, 1605, k)
    a.label(
        41,
        1040,
        f"ADI Lab    /    PiPER    ·    물리 기록 120 Hz    ·    {row['source']}   /   {row['groups'][0]} ↔ {row['groups'][1]}",
        20,
        GRAY,
    )
    a.label(
        1876, 1040, "선정 사례    ·    전체 성공률은 별도 집계", 21, GRAY, False, "r"
    )
    return a


def encode(target, clips, graphics):
    from imageio_ffmpeg import get_ffmpeg_exe

    rate = "15/2"
    args = [
        get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        rate,
        "-i",
        "pipe:0",
    ]
    graph = []
    for i, c in enumerate(clips):
        args += [
            "-threads",
            "1",
            "-framerate",
            rate,
            "-i",
            str(c["folder"] / "frame_%03d.png"),
        ]
        graph.append(
            f"[{i + 1}:v]crop=780:520:240:236,scale=900:600:flags=lanczos,format=rgb24[f{i}]"
        )
        graph.append(
            f"[{'l' if i else '0:v'}][f{i}]overlay=x={36 + 948 * i}:y=192:format=rgb:shortest=1[{'r' if i else 'l'}]"
        )
    args += [
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[r]",
        "-frames:v",
        "85",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for k in range(0, 673, 8):
            a = graphics(clips, k)
            proc.stdin.write(a.im.tobytes())
        proc.stdin.close()
        require(not proc.wait(timeout=90), "ffmpeg failed")


def assemble(tmp, name, rows, book, review):
    from imageio_ffmpeg import get_ffmpeg_exe

    ff = get_ffmpeg_exe()
    target = tmp / (name + ".mp4")
    poster = tmp / (name + "_poster.png")
    parts = []
    sources = []
    for i, row in enumerate(rows):
        clips = [clip(row, g, book) for g in row["groups"]]
        require(
            clips[0]["r"]["scene"] == clips[1]["r"]["scene"], "different conditions"
        )
        sources.append([c["key"] for c in clips])
        if not review:
            part = tmp / f"{name}_{i}.mp4"
            encode(
                part,
                clips,
                partial(panel, row=row, no=i + 1, count=len(rows), kind=name),
            )
            verify_movie(part, SIZE, 85, half=True)
            print(name, i + 1, [c["r"]["outcome"] for c in clips], flush=True)
            parts.append(f"file '{part.name}'")
    if review:
        target = GALLERY / target.name
        poster = ROOT / "docs" / poster.name
    else:
        playlist = tmp / (name + ".txt")
        playlist.write_text("\n".join(parts) + "\n")
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-nostdin",
                "-f",
                "concat",
                "-i",
                str(playlist),
                "-an",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
            timeout=90,
        )
        pos = 40 if name == "domain" else 49
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(target),
                "-vf",
                rf"select=eq(n\,{pos}),scale=1280:720:flags=lanczos",
                "-frames:v",
                "1",
                str(poster),
            ],
            check=True,
            timeout=60,
        )
    met = verify_movie(target, SIZE, len(rows) * 85, half=True)
    require(poster.stat().st_size > 20000, "missing poster")
    return met | dict(
        poster=poster.name, poster_sha256=digest(poster), selected=rows, replays=sources
    )


def build(review):
    cases = selected()
    book = get(CASES)
    require(cases == book["selected"], "wrong clips")
    with TemporaryDirectory(dir=GALLERY) as scratch:
        tmp = Path(scratch)
        data = {k: assemble(tmp, k, rows, book, review) for k, rows in cases.items()}
        if review:
            require(data == get(MANIFEST), "movie manifest changed")
        else:
            for value in data.values():
                (tmp / value["filename"]).replace(GALLERY / value["filename"])
                (tmp / value["poster"]).replace(ROOT / "docs" / value["poster"])
            put(MANIFEST, data)
        for n, val in data.items():
            print(n, val["frames"], "frames", val["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["render", "build", "verify"])
    phase_name = parser.parse_args().phase
    if phase_name == "render":
        render()
    else:
        build(phase_name == "verify")
