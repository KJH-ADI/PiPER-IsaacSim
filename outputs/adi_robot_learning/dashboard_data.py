"""Read-only views of local experiment data. No Kit, middleware or device imports."""

from functools import lru_cache
import json
import math
import struct
from threading import BoundedSemaphore
from zipfile import ZipFile
from records import ROOT, RUNS, get
from runner import folder_for

CONTROLS = frozenset(
    (
        "policy",
        "initial",
        "mask_xy",
        "mask_yaw",
        "mask_pose",
        "zero_transfer",
        "zero_release",
        "constant",
        "geometry",
    )
)
_READ_SLOT = BoundedSemaphore(1)


def overview():
    book = get(RUNS / "studies/level3.json")
    if not book:
        return {}
    cols = ("train", "test", "plan", "poses")
    result = {name: book[name] for name in cols}
    # The optional report is valid only for the exact set of finished runs.
    summary = get(ROOT / "research/placement_summary.json", {})
    if (
        book["poses"]
        and summary.get("poses_sha256") == book["poses"]
        and summary.get("test_ids") == book["test"]
        and summary.get("verified")
    ):
        result["contrasts"] = summary["contrasts"]
        result["gallery"] = all(
            (RUNS / "gallery" / name).is_file()
            for name in ("placement.mp4", "comparison.mp4")
        )
        result["release"] = (RUNS / "gallery/release.mp4").is_file()
        if (RUNS / "gallery/turn.mp4").is_file():
            example = get(ROOT / "research/placement_turn_video.json", {})
            result["turn_movie_id"] = example.get("origin")
        for name in ("edges", "response", "contacts", "exploration", "budget", "turn"):
            result[name] = (
                ROOT / "research" / ("placement_" + name + ".csv")
            ).is_file()
        if "gap_analysis" in summary:
            result["width_rates"] = summary["gap_analysis"]["rates"]
            result["width_contrasts"] = summary["gap_analysis"]["contrasts"]
    return result


def _raw(archive, key, count, width):
    """Only the little-endian C-order float32 v1 NPY files written by our recorder."""
    info = archive.getinfo(key + ".npy")
    data_size = 4 * 673 * count * width
    if info.file_size > data_size + 1024:
        raise ValueError("허용된 기록 크기를 벗어났습니다.")
    with archive.open(info) as src:
        magic = src.read(10)
        if len(magic) != 10 or magic[:8] != b"\x93NUMPY\x01\x00":
            raise ValueError("지원하지 않는 배열 형식입니다.")
        n = int.from_bytes(magic[8:], "little")
        if n > 1014 or n + 10 + data_size != info.file_size:
            raise ValueError("궤적 길이가 다릅니다.")
        expected = {
            "descr": "<f4",
            "fortran_order": False,
            "shape": (673, count, width),
        }
        header = src.read(n).strip().replace(b" ", b"").replace(b",}", b"}")
        if header != repr(expected).replace(" ", "").encode("ascii"):
            raise ValueError("기록의 자료형과 차원이 일치하지 않습니다.")
        # No pickle or general header parser. Infer all lengths from validated metadata.
        raw = src.read(data_size)
        if len(raw) != data_size:
            raise ValueError("궤적이 손상되었습니다.")
        return raw


def _rows(archive, key, count, width, index):
    raw = _raw(archive, key, count, width)
    item = struct.Struct(f"<{width}f")
    return [item.unpack_from(raw, item.size * (i * count + index)) for i in range(673)]


@lru_cache(maxsize=16)
def _samples(path, count, index, stamp):
    with _READ_SLOT, ZipFile(path) as z:
        states = _rows(z, "states", count, 15, index)
        forces = _rows(z, "force_n", count, 5, index)
        velocities = _rows(z, "velocity", count, 6, index)
    rows = []
    for s, f, v in zip(states, forces, velocities):
        if not all(map(math.isfinite, s + f + v)):
            raise ValueError("유효하지 않은 기록입니다.")
        rows.append(
            [
                *(round(x * 1000, 2) for x in s[8:11]),
                round((s[6] - s[7]) * 1000, 2),
                *(round(x, 5) for x in f),
                round(math.hypot(*v[:3]) * 1000, 2),
                round(math.hypot(*v[3:]), 4),
                int(min(f[:2]) > 0.02),
                int(max(f[2:]) > 0.1),
            ]
        )
    return rows


def checked_trace(key, method, index):
    folder = folder_for(key)
    result = get(folder / "result.json", {})
    count = result.get("episodes")
    if (
        method not in CONTROLS
        or type(count) is not int
        or type(index) is not int
        or not 0 <= index < count <= 1024
        or result.get("task") != "place"
        or method not in result.get("recorded_methods", ["policy"])
        or get(folder / "state.json", {}).get("status") != "completed"
    ):
        raise ValueError("완료된 이송 궤적과 번호를 선택하세요.")
    file = folder / ("replay.npz" if method == "policy" else f"trace_{method}.npz")
    if file.is_symlink() or not file.is_file():
        raise ValueError("이 조건에는 저장된 궤적이 없습니다.")
    return file, count, result


def samples(key, method, index):
    file, count, _ = checked_trace(key, method, index)
    rows = _samples(file, count, index, file.stat().st_mtime_ns)
    return dict(
        id=key,
        index=index,
        method=method,
        hz=120,
        columns=[
            "x_mm",
            "y_mm",
            "z_mm",
            "gap_mm",
            "left_n",
            "right_n",
            "table_n",
            "tray_n",
            "arm_n",
            "speed_mm_s",
            "spin_rad_s",
            "bilateral_force",
            "hit",
        ],
        samples=rows,
    )


def validations(key):
    folder = folder_for(key)
    path = folder / "validation.jsonl"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("개발 결과가 없습니다.")
    records = []
    for line in path.read_text().splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            break
        records.append(
            {
                name: data[name]
                for name in (
                    "checkpoint_iteration",
                    "successes",
                    "episodes",
                    "success_rate",
                    "collision_rate",
                    "drop_rate",
                    "mean_landing_error_mm",
                )
            }
        )
    return records


def widths(key, method):
    file, count, result = checked_trace(key, method, 0)
    if result.get("evaluation") != "piper-place-v3":
        raise ValueError("파지 폭 추가 분석은 v3 전용입니다.")
    data = file.with_name("episodes.json" if method == "policy" else f"{method}.json")
    if data.is_symlink() or data.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("에피소드 파일을 확인하세요.")
    return _width_summary(
        file, count, data, data.stat().st_mtime_ns, file.stat().st_mtime_ns
    )


@lru_cache(maxsize=32)
def _width_summary(file, count, data, _created, _stamp):
    # Bounded lookup for a side-by-side view of the frozen rule and the width check.
    import sys

    if sys.byteorder != "little":
        raise ValueError("지원하지 않는 바이트 순서입니다.")
    episodes = get(data)
    if len(episodes) != count:
        raise ValueError("에피소드 수가 일치하지 않습니다.")
    with _READ_SLOT, ZipFile(file) as z:
        t = memoryview(_raw(z, "states", count, 15)).cast("f")
        f = memoryview(_raw(z, "force_n", count, 5)).cast("f")
        return [
            _width_one(t, f, count, i, episode) for i, episode in enumerate(episodes)
        ]


def _width_one(t, f, n, i, row):
    """Evaluate only the predicates that change under a different maximum jaw width."""
    maximum = 0.04 * math.sqrt(2) + 0.002

    def height_sample(k):
        return t[(k * n + i) * 15 + 10]

    def gap(k):
        j = (k * n + i) * 15
        return t[j + 6] - t[j + 7]

    def both(k):
        j = (k * n + i) * 5
        return f[j] > 0.02 and f[j + 1] > 0.02

    def grip(k):
        return both(k) and 0.029 < gap(k) < maximum

    def classify():
        if sum(grip(k) for k in range(137, 145)) < 6:
            return 1
        if (
            not grip(240)
            or sum(grip(k) for k in range(233, 241)) < 6
            or min(height_sample(k) for k in range(233, 241)) < 0.09
        ):
            return 2
        if not grip(432):
            return 3
        misses = 0
        valid = 0
        for k in range(240, 433):
            if k <= 384 and height_sample(k) < 0.055:
                return 3
            if grip(k):
                valid += 1
                misses = 0
            else:
                misses += 1
                if misses >= 7:
                    return 3
        if row["collision"]:
            return 4
        if valid / 193 < 0.95 or row["rim_margin_mm"] < 2:
            return 5
        for code, name in enumerate(("aligned", "lowered", "detached", "stable"), 6):
            if not row[name]:
                return code
        return 0

    return [classify(), round(gap(144) * 1000, 3), int(both(144))]


def yaw_pairs(key, seed):
    """Matched observations and results, read only from a completed full-turn probe."""
    folder = folder_for(key)
    info = get(folder / "state.json", {})
    if (
        not info.get("turn_probe")
        or info.get("status") != "completed"
        or type(seed) is not int
        or seed not in (7, 19, 42, 73, 101)
    ):
        raise ValueError("unavailable full-turn probe")
    audit = get(folder / "audit.json", {})
    if (
        not audit.get("verified")
        or audit.get("id") != key
        or seed not in audit.get("seeds", [])
    ):
        raise ValueError("unverified full-turn comparison")
    return _turn_pairs(key, seed)


@lru_cache(maxsize=5)
def _turn_pairs(key, seed):
    folder = folder_for(key)

    def project(row):
        return dict(
            approach=48 * row["actions"]["align_yaw"],
            outcome=row["outcome"],
            stable=row["stable"],
            collision=row["collision"],
            height=row["end_z_mm"],
            force=row["grip_force_n"],
        )

    def source(batch, label):
        path = folder / f"turn_{batch}_{seed}_{label}.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2000000:
            raise ValueError("unavailable yaw evidence")
        v = get(path)
        if not isinstance(v, list) or len(v) != 128:
            raise ValueError("yaw batch size")
        return v

    pairs = []
    for batch in range(3):
        raw = source(batch, "raw")
        square = source(batch, "xy_yaw")
        for i, (r, s) in enumerate(zip(raw, square)):
            if (
                r["index"] != i
                or s["index"] != i
                or any(
                    not math.isclose(r[field], s[field], abs_tol=1e-5)
                    for field in ("x_m", "y_m", "yaw_deg")
                )
            ):
                raise ValueError("mismatched observations")
            pairs.append(
                dict(
                    x=1000 * r["x_m"],
                    y=1000 * r["y_m"],
                    yaw=r["yaw_deg"],
                    square=(r["yaw_deg"] + 45) % 90 - 45,
                    raw=project(r),
                    aligned=project(s),
                )
            )
    return pairs
