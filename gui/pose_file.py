import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = ("above_pick", "pick", "above_bin", "home")
NAMES = ("큐브 위", "집는 위치", "상자 위", "준비 자세")
ORDER = (0, 1, 0, 2, 3)
LIMITS = json.loads((ROOT / "limits.json").read_text())


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("중복된 목표 이름")
    return dict(pairs)


def parse(data, ranges):
    poses = json.loads(data, object_pairs_hook=unique)
    # Older previews include a separate lower pose. It is never executed.
    if isinstance(poses, dict) and set(poses) == set(KEYS) | {"release"}:
        del poses["release"]
    if not isinstance(poses, dict) or set(poses) != set(KEYS):
        raise ValueError("목표 자세 4개의 이름을 확인하세요")
    result = []
    for key in KEYS:
        row = poses[key]
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError(key + " 6축 필요")
        for j, (v, (lo, hi, _), (rlo, rhi)) in enumerate(
            zip(row, LIMITS, ranges, strict=True), 1
        ):
            if (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or not lo <= v <= hi
                or not rlo <= math.radians(v) <= rhi
            ):
                raise ValueError(f"{key} J{j} 값 또는 범위 오류")
        result.append(tuple(round(v * 1000) for v in row))
    if result[-1] != (-4000, 0, 0, 0, 19000, 0):
        raise ValueError("저장된 준비 자세와 다릅니다")
    return tuple(result)
