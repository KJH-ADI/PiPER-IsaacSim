"""Assemble silent case studies from measured PiPER trajectories and rendered frames."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from records import get, put, ROOT, RUNS
from runner import folder_for

SEED = 42
TAGS = ("fixed", "xy", "yaw", "xy_yaw")
TITLES = {
    "fixed": "한 자세 고정",
    "xy": "위치만 무작위",
    "yaw": "방향만 무작위",
    "xy_yaw": "위치와 방향 무작위",
}
STEPS = (
    "접근",
    "하강",
    "파지",
    "인양",
    "인양",
    "운반",
    "운반",
    "트레이 도착",
    "내려놓기",
    "손 떼기",
    "후퇴",
    "정착 확인",
    "정착 확인",
    "정착 확인",
)
GALLERY = RUNS / "gallery"
MANIFEST = GALLERY / "cases.json"
TARGETS = ((-35, -40, -38), (35, 40, 38), (-28, 35, 12))


def choose(poses):
    if len(poses) < 4:
        raise ValueError("need at least 4 poses")
    xyz = [(p[0] * 1000, p[1] * 1000, math.degrees(p[2])) for p in poses]
    indices = [0]
    for target in TARGETS:

        def distance(i):
            return sum(
                ((x - y) / w) ** 2 for x, y, w in zip(xyz[i], target, (40, 45, 40))
            )

        best = min((i for i in range(len(xyz)) if i not in indices), key=distance)
        indices.append(best)
    return indices


def examples():
    study = get(RUNS / "studies/level3.json")
    report = get(ROOT / "research/placement_summary.json", {})
    if not report.get("verified") or study["test"] != report["test_ids"]:
        raise ValueError("Finish and verify the study first")
    sources = {k: study["test"][f"{SEED}-{k}"] for k in TAGS}
    poses = get(folder_for(sources["xy_yaw"]) / "paired_trials.json")["spawns"]
    index = choose(poses)
    return dict(
        sources=sources, indices=index, poses=[poses[i] for i in index], seed=SEED
    )


def check_frames(source, replay, index):
    import numpy as np

    a, b = folder_for(source), folder_for(replay)
    if get(b / "state.json")["status"] != "completed":
        raise RuntimeError(f"{replay} not complete")
    rendered = get(b / "render.json")
    records = get(b / "frames.json")
    if len(records) != 85 or rendered["env_index"] != index or not rendered["success"]:
        raise ValueError("incomplete render")
    with np.load(a / "replay.npz", allow_pickle=False) as raw:
        trace = raw["states"][:, index]
        spawn = raw["spawns"][index]
        forces = raw["force_n"][:, index]
    episode = get(a / "episodes.json")[index]
    if episode != rendered["episode"]:
        raise ValueError("episode mismatch")
    for i, r in enumerate(records):
        q = trace[8 * i]
        if (
            r["sample"] != 8 * i
            or r["filename"] != f"frame_{i:03}.png"
            or not (b / r["filename"]).is_file()
            or not np.allclose(q[:6], r["joints_rad"])
            or not np.allclose(q[8:11], r["cube_position_m"])
            or not np.allclose(q[11:], r["cube_xyzw"])
            or abs(float((q[6] - q[7]) * 1000) - r["gap_mm"]) > 0.001
        ):
            raise ValueError(f"frame mismatch {source} {replay} {index} {i}")
    return dict(
        source=source,
        replay=replay,
        folder=b,
        trace=trace,
        spawn=spawn,
        forces=forces,
        episode=episode,
        index=index,
    )


def render():
    # Rendering reuses stored trajectories. It never calls the policy or simulates a new trial.
    from scripts.benchmark import run

    GALLERY.mkdir(parents=True, exist_ok=True)
    plan = examples()
    book = get(MANIFEST, dict(**plan, videos={}))
    if any(plan[k] != book[k] for k in plan):
        raise ValueError("existing gallery is for a different study")
    for tag in TAGS:
        source = book["sources"][tag]
        entries = book["videos"].setdefault(tag, {})
        for idx in book["indices"][: 4 if tag == "xy_yaw" else 2]:
            if str(idx) in entries:
                key = entries[str(idx)]
                if get(folder_for(key) / "state.json")["status"] != "completed":
                    raise RuntimeError(key)
                continue
            if idx == 0:
                key = source
            else:
                key = run(mode="render", source=source, replay_index=idx)
            entries[str(idx)] = key
            put(MANIFEST, book)
    print(json.dumps(book))


def gallery():
    book = get(MANIFEST)
    if not book or any(book[k] != v for k, v in examples().items()):
        raise ValueError("missing gallery")
    clips = {}
    for tag in TAGS:
        for idx in book["indices"][: 4 if tag == "xy_yaw" else 2]:
            clips[tag, idx] = check_frames(
                book["sources"][tag], book["videos"][tag][str(idx)], idx
            )
    for idx in book["indices"][:2]:
        for tag in TAGS:
            if (
                clips[tag, idx]["spawn"].tolist()
                != clips["xy_yaw", idx]["spawn"].tolist()
            ):
                raise ValueError("different initial pose")
    return clips, book["indices"]


INK = "#152D34"
GRAY = "#425B61"
MUTED = "#60747A"
GREEN = "#10675C"
MINT = "#E0F2EA"
AMBER = "#994B13"
TANGERINE = "#F39A39"
PALE = "#F0F4F3"
LIGHT = "#DDE6E4"
BLUE = "#4768A8"
WHITE = "#FFFFFF"
RED = "#9D3529"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
FONTS = {}


class Canvas:
    """Data panel only. FFmpeg composites unmodified recorded views over open slots."""

    def __init__(self, width, height):
        from PIL import Image, ImageDraw

        self.im = Image.new("RGB", (width, height), PALE)
        self.d = ImageDraw.Draw(self.im)

    def label(self, x, y, text, size=21, color=INK, bold=False, align="l", max_width=0):
        from PIL import ImageFont

        name = "Bold" if bold else "Regular"
        while True:
            if (size, name) not in FONTS:
                FONTS[size, name] = ImageFont.truetype(
                    str(FONT_DIR / ("NotoSansCJK-" + name + ".ttc")), size, index=1
                )
            font = FONTS[size, name]
            if not max_width or font.getlength(text) <= max_width or size < 13:
                break
            size -= 1
        if max_width and font.getlength(text) > max_width:
            raise ValueError(f"label overflow: {text}")
        self.d.text((x, y), text, font=font, fill=color, anchor=align + "m")

    def panel(self, x, y, w, h, fill=WHITE, r=15):
        self.d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=fill)

    def line(self, x, y, x2, y2, c=LIGHT, w=1):
        self.d.line((x, y, x2, y2), fill=c, width=w)


def pose(c):
    x, y, z = c["spawn"]
    return f"X {1000 * x:+.1f} mm     Y {1000 * y:+.1f} mm     회전 {math.degrees(z):+.1f}°"


def observed(c, i):
    q = c["trace"][i]
    f = c["forces"][i]
    return float(q[10]) * 1000, float(q[6] - q[7]) * 1000, float(f[0]), float(f[1])


def status(c):
    r = c["episode"]
    if r["success"]:
        return "이송 성공", GREEN
    code = r["code"]
    return (
        "",
        "파지 기준 미달",
        "인양 기준 미달",
        "조기 낙하",
        "충돌",
        "운반 기준 미달",
        "트레이 이탈",
        "높이 기준 미달",
        "분리 지연",
        "정착 기준 미달",
    )[code], RED


def timeline(canvas, x, y, w, i):
    canvas.line(x, y, x + w, y, LIGHT, 6)
    if i:
        canvas.line(x, y, x + round(w * i / 672), y, GREEN, 6)
    pos = x + round(w * i / 672)
    canvas.d.ellipse((pos - 7, y - 7, pos + 7, y + 7), fill=GREEN)


def plot_z(canvas, c, x, y, w, h, i):
    highs = c["trace"][:, 10] * 1000
    ceiling = max(160, 40 * math.ceil(float(highs.max()) / 40))
    line = [
        (x + round(w * j / 672), y + h - round(float(highs[j]) * h / ceiling))
        for j in range(673)
    ]
    for k in [0, ceiling / 2, ceiling]:
        v = y + h - round(h * k / ceiling)
        canvas.line(x, v, x + w, v, LIGHT, 1)
        canvas.label(x - 10, v, str(int(k)), 14, MUTED, False, "r")
    canvas.d.line(line, fill="#CAD7D5", width=3)
    if i:
        canvas.d.line(line[: i + 1], fill=GREEN, width=4)
    xp, yp = line[i]
    canvas.line(xp, y, xp, y + h, AMBER)
    canvas.d.ellipse(
        (xp - 6, yp - 6, xp + 6, yp + 6), fill=TANGERINE, outline=AMBER, width=1
    )


def single_panel(c, number, total, i, subtitle="미사용 시험  ·  학습 시드 42"):
    a = Canvas(1440, 810)
    a.panel(0, 0, 1440, 79, WHITE, 0)
    a.panel(26, 18, 126, 44, GREEN, 9)
    a.label(89, 39, "ADI LAB", 22, WHITE, True, "m")
    a.label(175, 38, "PiPER   /   무작위 큐브 이송", 30, INK, True)
    a.label(1410, 38, subtitle, 21, GRAY, False, "r")
    a.panel(1005, 96, 410, 640, WHITE)
    a.label(1030, 126, "기준점 대비 위치·회전", 19, MUTED)
    a.label(1390, 126, f"배치 #{c['index']}", 19, GREEN, True, "r")
    a.label(1030, 166, pose(c), 20, INK, True, "l", 356)
    a.line(1030, 199, 1390, 199)
    z, g, f1, f2 = observed(c, i)
    a.label(1030, 235, "동작", 19, MUTED)
    a.label(1390, 232, STEPS[min(13, i // 48)], 28, GREEN, True, "r")
    metrics = [
        ("큐브 중심 높이", f"{z:.1f} mm"),
        ("그리퍼 간격", f"{g:.1f} mm"),
        ("접촉력  L  /  R", f"{f1:.1f}  /  {f2:.1f} N"),
    ]
    for k, (name, val) in enumerate(metrics):
        y = 290 + 49 * k
        a.label(1030, y, name, 19, GRAY)
        a.label(1390, y, val, 24, INK, True, "r", 207)
    a.line(1030, 427, 1390, 427)
    a.label(1030, 462, "큐브 높이 변화", 21, INK, True)
    a.label(1390, 462, "mm", 16, MUTED, False, "r")
    plot_z(a, c, 1069, 508, 313, 98, i)
    outcome, col = status(c)
    a.panel(1025, 643, 370, 69, MINT if col == GREEN else "#FFF1EA", 10)
    a.label(1045, 677, "전체 판정", 18, GRAY)
    a.label(1376, 677, outcome, 24, col, True, "r", 215)
    a.label(27, 773, f"{number:02}  /  {total:02}", 23, GREEN, True)
    a.label(180, 773, "위치 + 방향 PPO", 20, INK, True)
    timeline(a, 391, 774, 788, i)
    a.label(1410, 773, f"{i / 120:.2f}  /  5.60 초", 21, INK, True, "r")
    return a


def group_panel(clips, number, total, i):
    a = Canvas(1920, 1080)
    first = clips[0]
    a.panel(0, 0, 1920, 88, WHITE, 0)
    a.label(31, 41, "PiPER  /  훈련 조건별 이송 비교", 34, INK, True)
    a.label(801, 42, f"시험 #{first['index']}", 23, GREEN, True)
    a.label(936, 42, pose(first), 23, GRAY, False, "l", 605)
    a.label(1886, 42, "시뮬레이션  ·  학습 시드 42", 22, GRAY, False, "r")
    for j, (label, c) in enumerate(zip(TAGS, clips)):
        x, y = (24 if j % 2 == 0 else 970), (106 if j < 2 else 567)
        a.panel(x, y, 926, 444)
        ox = x + 659
        a.label(ox, y + 38, TITLES[label], 25, GREEN if j == 3 else INK, True, "l", 246)
        a.line(ox, y + 66, x + 904, y + 66)
        z, g, f1, f2 = observed(c, i)
        a.label(ox, y + 96, "큐브 높이", 19, MUTED)
        a.label(ox + 241, y + 96, f"{z:.1f} mm", 22, INK, True, "r")
        a.label(ox, y + 139, "간격", 19, MUTED)
        a.label(ox + 241, y + 139, f"{g:.1f} mm", 22, INK, True, "r")
        a.label(ox, y + 183, "양측 중 작은 힘", 18, MUTED)
        a.label(ox + 241, y + 183, f"{min(f1, f2):.1f} N", 21, INK, True, "r", 105)
        a.line(ox, y + 215, x + 904, y + 215)
        a.label(ox, y + 245, "기본 판정", 17, MUTED)
        outcome, col = status(c)
        a.label(ox, y + 281, outcome, 26, col, True, "l", 232)
        a.label(ox, y + 332, "마지막 1초 정착", 17, MUTED)
        stable = c["episode"]["stable"]
        a.label(
            ox + 240,
            y + 332,
            "예" if stable else "아니요",
            19,
            GREEN if stable else RED,
            True,
            "r",
        )
        act = c["episode"]["actions"]
        a.panel(ox - 5, y + 370, 252, 50, PALE, 7)
        a.label(ox + 7, y + 394, "접근 각도", 17, GRAY)
        a.label(ox + 232, y + 394, f"{48 * act['align_yaw']:+.1f}°", 22, INK, True, "r")
    a.label(31, 1044, f"장면 {number} / {total}", 20, GREEN, True)
    a.label(210, 1044, STEPS[min(13, i // 48)], 22, INK, True)
    timeline(a, 380, 1044, 1260, i)
    a.label(1889, 1044, f"{i / 120:.2f}  /  5.60 초", 22, INK, True, "r")
    return a


def transcode(target, clips, number, total, preview=False, *, diagnostic=None):
    """FFmpeg consumes the recorded PNGs and a new, independent RGB data panel."""
    from imageio_ffmpeg import get_ffmpeg_exe

    single = len(clips) == 1
    pair = diagnostic is not None
    if pair and len(clips) != 2:
        raise ValueError("expected two clips")
    fps = "15/2" if pair else "15"
    crop = "crop=684:456:238:122," if pair else ""

    width, height = (1440, 810) if single else (1920, 1080)
    frame_size = (900, 600) if pair else ((960, 640) if single else (630, 420))
    ffmpeg = get_ffmpeg_exe()
    args = [
        ffmpeg,
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        fps,
        "-i",
        "pipe:0",
    ]
    graph = []
    for i, c in enumerate(clips):
        args += [
            "-threads",
            "1",
            "-framerate",
            fps,
            "-i",
            str(c["folder"] / "frame_%03d.png"),
        ]
        x, y = (
            (24, 96)
            if single
            else ((36 if i % 2 == 0 else 982), (118 if i < 2 else 579))
        )
        if pair:
            x, y = 36 + 948 * i, 192
        w, h = frame_size
        graph.extend(
            [
                f"[{i + 1}:v]{crop}scale={w}:{h}:flags=lanczos,format=rgb24[v{i}]",
                f"[{str(i) + 'p' if i else '0:v'}][v{i}]overlay=x={x}:y={y}:format=rgb:shortest=1[{i + 1}p]",
            ]
        )
    args += [
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        ";".join(graph),
        "-map",
        f"[{len(clips)}p]",
        "-frames:v",
        "85",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for i in range(0, 673, 8):
            if pair:
                a = diagnostic(clips, i)
            elif single:
                a = single_panel(
                    clips[0],
                    number,
                    total,
                    i,
                    **({"subtitle": "개발 진단  ·  학습 시드 123"} if preview else {}),
                )
            else:
                a = group_panel(clips, number, total, i)
            proc.stdin.write(a.im.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError("video encoding failed")


def verify_movie(target, size, expected, *, half=False):
    from imageio_ffmpeg import get_ffmpeg_exe

    args = [
        get_ffmpeg_exe(),
        "-v",
        "error",
        "-i",
        str(target),
        "-map",
        "0:v:0",
        "-f",
        "framemd5",
        "-",
    ]
    text = subprocess.check_output(args, text=True, timeout=100)
    records = [line for line in text.splitlines() if line and not line.startswith("#")]
    unique = len(set(r.split(",")[-1] for r in records))
    if (
        len(records) != expected
        or f"{size[0]}x{size[1]}" not in text
        or unique < expected * 0.92
        or ("2/15" if half else "1/15") not in text
    ):
        raise ValueError((len(records), text[:500], unique))
    return dict(
        filename=target.name,
        size=list(size),
        frames=expected,
        distinct=unique,
        rate=7.5 if half else 15,
        seconds=expected / (7.5 if half else 15),
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )


def combine(directory, name, groups):
    from imageio_ffmpeg import get_ffmpeg_exe

    size = (1440, 810) if len(groups[0]) == 1 else (1920, 1080)
    tmp_list = directory / (name + ".txt")
    with tmp_list.open("w") as playlist:
        for j, clips in enumerate(groups):
            output = directory / f"{name}_{j}.mp4"
            transcode(output, clips, j + 1, len(groups))
            print(name, j + 1, verify_movie(output, size, 85)["frames"], flush=True)
            playlist.write(f"file '{output.name}'\n")
    target = directory / (name + ".mp4")
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
            "-f",
            "concat",
            "-i",
            str(tmp_list),
            "-an",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
        timeout=100,
    )
    # MP4 concatenation may adjust the time base. Decode all frames to verify the actual count.
    evidence = verify_movie(target, size, len(groups) * 85)
    return target, evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "render", "preview", "compose"))
    args = p.parse_args()
    if args.action == "plan":
        print(examples())
        return
    if args.action == "render":
        render()
        return
    base = (ROOT / "../../work").resolve()
    if not base.is_dir():
        base = ROOT / ".runtime"
    if args.action == "preview":
        clip = check_frames("20261226-132307-abae4c", "20261226-132307-abae4c", 0)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            target = Path(temp) / "preview.mp4"
            transcode(target, [clip], 1, 1, True)
            print(verify_movie(target, (1440, 810), 85))
            target.replace(base / "test_gallery.mp4")
        return
    clips, indices = gallery()
    with tempfile.TemporaryDirectory(dir=base) as temp:
        jobs = {
            "placement": [[clips["xy_yaw", i]] for i in indices],
            "comparison": [[clips[k, i] for k in TAGS] for i in indices[:2]],
        }
        if any((GALLERY / (k + ".mp4")).exists() for k in jobs):
            raise FileExistsError(
                "Existing gallery. Preserve it and use a new study name."
            )
        movies = [combine(Path(temp), k, v) for k, v in jobs.items()]
        for video, _ in movies:
            video.replace(GALLERY / video.name)
        put(
            ROOT / "research/placement_videos.json",
            dict(**get(MANIFEST), movies=[m for _, m in movies]),
        )


if __name__ == "__main__":
    main()
