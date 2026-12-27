"""Registry-bound loopback views of the v4.1 evidence.
The dashboard process uses the standard library, no simulator or pickle loader.
"""

import csv
import math
import struct
from functools import lru_cache
from zipfile import ZipFile
from dashboard_data import _rows, _READ_SLOT
from domain.config import VERSION
from records import get, RUNS, ROOT
from runner import folder_for
from scripts.place_study import digest


@lru_cache(maxsize=2)
def _optics_table(path, stamp, fingerprint, source_ids):
    if path.is_symlink() or not path.is_file() or digest(path) != fingerprint:
        raise ValueError("unverified optics report")
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["frame"]) % 5:
                continue
            if (
                row["id"] not in source_ids
                or row["category"] != "palette_same"
                or int(row["pair"]) != len(rows) % 64
            ):
                raise ValueError("unexpected color study order")
            rows.append(
                [row["scene_seed"], int(row["pair"]), round(float(row["gain"]), 3)]
            )
    if len(rows) != 128:
        raise ValueError("incomplete color study")
    return rows


def overview():
    book = get(RUNS / "studies/domain.json", {})
    report = get(ROOT / "research/domain_summary.json", {})
    usable = report.get("verified") and report.get("run_ids") == {
        k: book.get(k, {})
        for k in ("train", "primary", "stress", "faults", "factorial", "camera")
    }
    bias = get(ROOT / "research/domain_bias.json", {})
    extra = get(RUNS / "studies/domain_bias.json", {})
    if (
        not bias.get("verified")
        or not usable
        or bias.get("runs") != extra.get("jobs")
        or bias.get("source") != book.get("sensors")
        or extra.get("signature", {}).get("train") != book.get("train")
    ):
        bias = None
    transfer = get(ROOT / "research/domain_transfer.json", {})
    supplement = get(RUNS / "studies/domain_transfer.json", {})
    if (
        not transfer.get("verified")
        or not usable
        or transfer.get("train") != supplement.get("train")
        or transfer.get("runs") != supplement.get("test")
        or transfer.get("original") != book.get("train")
    ):
        transfer = None
    exchange = get(ROOT / "research/domain_exchange.json", {})
    prepared = get(RUNS / "studies/domain_exchange.json", {})
    if (
        not transfer
        or not exchange.get("verified")
        or exchange.get("runs") != prepared.get("jobs")
        or exchange.get("source") != prepared.get("signature", {}).get("source")
        or exchange.get("source", {}).get("stress") != supplement.get("train")
        or exchange.get("derived")
        != {k: v["id"] for k, v in prepared.get("derived", {}).items()}
    ):
        exchange = None
    optics = get(ROOT / "research/domain_optics.json", {})
    pictures = get(RUNS / "studies/domain_optics.json", {})
    if (
        not usable
        or not optics.get("verified")
        or optics.get("runs") != pictures.get("runs")
        or optics.get("source") != book.get("sensors")
    ):
        optics = None
    else:
        table = ROOT / "research/domain_optics_cases.csv"
        try:
            optics["views"] = _optics_table(
                table,
                table.stat().st_mtime_ns,
                optics["tables"][table.name],
                tuple(optics["runs"].values()),
            )
        except (ValueError, OSError, KeyError):
            optics = None
    return dict(
        exchange=exchange,
        optics=optics,
        transfer=transfer,
        bias=bias,
        spec=get(ROOT / "configs/domain.json"),
        version=VERSION,
        plan=book.get("plan"),
        runs={
            k: book.get(k, {})
            for k in (
                "train",
                "primary",
                "stress",
                "faults",
                "factorial",
                "camera",
                "sensors",
            )
        },
        summary={
            k: report[k]
            for k in (
                "verified",
                "panels",
                "guard",
                "sweep",
                "camera",
                "csv_sha256",
                "run_ids",
            )
            if k in report
        }
        if usable
        else None,
        media=get(RUNS / "gallery/domain.json", {}),
    )


def group_path(key, group):
    folder = folder_for(key)
    result = get(folder / "result.json", {})
    audit = get(folder / "audit.json", {})
    if (
        get(folder / "state.json", {}).get("status") != "completed"
        or result.get("evaluation") != VERSION
        or not audit.get("verified")
        or type(group) != int
        or not 0 <= group < len(result.get("groups", []))
    ):
        raise ValueError("검증된 물성 실험이 필요합니다.")
    r = result["groups"][group]
    meta = audit["groups"][group]
    n = r["episodes"]
    stem = f"stage_{group:03d}"
    path = folder / (stem + ".npz")
    if not (
        r["stem"] == meta["stem"] == stem
        and 1 <= n <= 128
        and meta["episodes"] == n
        and path.is_file()
        and not path.is_symlink()
    ):
        raise ValueError("wrong group")
    stamp = path.stat().st_mtime_ns
    if filehash(path, stamp) != meta["sha256"]:
        raise ValueError("changed trace")
    return path, n, stamp, meta


@lru_cache(maxsize=40)
def filehash(path, stamp):
    return digest(path)


def _column(z, name, n, code, width=None, steps=None):
    item = struct.Struct("<" + str(width or 1) + code)
    expected = dict(
        descr={"f": "<f4", "q": "<i8", "?": "|b1"}[code],
        fortran_order=False,
        shape=(steps, n, width) if steps else ((n,) if width is None else (n, width)),
    )
    info = z.getinfo(name + ".npy")
    with z.open(info) as fh:
        magic = fh.read(10)
        if len(magic) != 10 or magic[:8] != b"\x93NUMPY\x01\x00":
            raise ValueError("not NPY")
        size = int.from_bytes(magic[8:], "little")
        if size > 1014 or info.file_size != (steps or 1) * n * item.size + size + 10:
            raise ValueError("wrong size")
        header = fh.read(size).strip().replace(b" ", b"").replace(b",}", b"}")
        if header != repr(expected).replace(" ", "").encode("ascii"):
            raise ValueError(f"wrong column {name}")
        raw = fh.read(n * item.size)
    if len(raw) != n * item.size:
        raise ValueError("short data")
    vals = list(item.iter_unpack(raw))
    if not all(math.isfinite(v) for row in vals for v in row):
        raise ValueError("nonfinite values")
    return [list(row) if width else row[0] for row in vals]


@lru_cache(maxsize=12)
def _cases(path, n, stamp):
    with _READ_SLOT, ZipFile(path) as z:
        cols = dict(
            cases=_column(z, "cases", n, "f", 12),
            actions=_column(z, "actions", n, "f", 9),
            sensed=_column(z, "sensed", n, "f", 4),
            start_pose=[r[:3] for r in _column(z, "inputs", n, "f", 18, 6)],
        )
        for key in ("code", "abort", "abort_tick"):
            cols[key] = _column(z, key, n, "q")
        for key in (
            "grasp",
            "lift",
            "drop",
            "collision",
            "transfer_started",
            "stable",
            "empty_start",
            "detached",
            "success",
        ):
            cols[key] = _column(z, key, n, "?")
        for key in (
            "landing_error_mm",
            "rim_margin_mm",
            "lift_height_mm",
            "release_bottom_mm",
            "tray_peak_n",
            "arm_peak_n",
            "table_peak_n",
        ):
            cols[key] = _column(z, key, n, "f")
    return [{k: v[i] for k, v in cols.items()} for i in range(n)]


def cases(key, group):
    path, n, stamp, meta = group_path(key, group)
    values = _cases(path, n, stamp)
    return [row | dict(drift_mm=meta["drift_mm"][i]) for i, row in enumerate(values)]


@lru_cache(maxsize=12)
def _trace(path, n, stamp, index):
    with _READ_SLOT, ZipFile(path) as z:
        t = _rows(z, "states", n, 15, index)
        f = _rows(z, "force_n", n, 5, index)
    samples = []
    for x, a in zip(t, f):
        if not all(math.isfinite(v) for v in x + a):
            raise ValueError("invalid episode")
        qx, qy, qz, qw = x[11:15]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        samples.append(
            [
                round(v, 4)
                for v in (
                    x[8] * 1000,
                    x[9] * 1000,
                    x[10] * 1000,
                    yaw * 180 / math.pi,
                    (x[6] - x[7]) * 1000,
                    *a[:2],
                    max(a[2:]),
                )
            ]
        )
    return samples


def trace(key, group, index):
    path, n, stamp, meta = group_path(key, group)
    if type(index) != int or not 0 <= index < n:
        raise ValueError("unknown episode")
    return _trace(path, n, stamp, index)


def cohort(part):
    """Matched scene filters for the two main comparisons, never mix in pilot data."""
    if part not in ("primary", "stress"):
        raise ValueError("unknown comparison")
    verified = overview()["summary"]
    if not verified:
        raise ValueError("unverified comparison")
    files = [ROOT / f"research/domain_{k}.csv" for k in ("scenes", "outcomes")]
    if any(f.is_symlink() or not f.is_file() for f in files):
        raise ValueError("unknown result")
    signature = tuple(verified["csv_sha256"][k] for k in ("scenes", "outcomes"))
    stamp = tuple(
        (f.stat().st_mtime_ns, f.stat().st_size, f.stat().st_ino) for f in files
    )
    return _cohort(part, tuple(verified["run_ids"][part].values()), signature, stamp)


@lru_cache(maxsize=2)
def _cohort(part, runs, signature, stamp):
    import csv
    import hashlib
    import io

    def rows(name, checksum):
        data = (ROOT / f"research/domain_{name}.csv").read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("changed comparison file")
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            if row["part"] == part:
                if row["id"] not in runs:
                    raise ValueError("unknown run")
                yield (row["id"], int(row["index"])), row

    fields = (
        "side_mm",
        "mass_g",
        "mu_s",
        "mu_d",
        "tray_width_mm",
        "tray_depth_mm",
        "rim_mm",
        "x_mm",
        "y_mm",
        "yaw_deg",
    )
    with _READ_SLOT:
        output = {}
        for key, line in rows("scenes", signature[0]):
            output[key] = dict(
                id=key[0],
                index=key[1],
                spec=[round(float(line[f]), 5) for f in fields],
                cube=int(line["cube_color"]),
                tray=int(line["tray_color"]),
                ppo=[],
                geometry=[],
                nominal=[],
            )
        for key, line in rows("outcomes", signature[1]):
            m = line["method"]
            if m in ("ppo", "nominal", "geometry"):
                output[key][m].append(
                    [
                        int(line[k])
                        for k in ("group", "success", "aborted", "drop", "collision")
                    ]
                )
        if len(output) != 128 * len(runs) or any(
            len(item["ppo"]) != 5
            or len(item["nominal"]) != 5
            or len(item["geometry"]) != 1
            for item in output.values()
        ):
            raise ValueError("incomplete trial set")
        return list(output.values())
