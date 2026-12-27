"""Vary opaque surface colors and illumination in isolated, sensor-only RTX scenes.
Use python3 -B -m scripts.domain_optics pilot | collect, then the Isaac Python
interpreter for report | verify. No robot, physical interface or policy calls.
"""

import argparse
import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
import uuid

from records import ROOT, RUNS, put, get
from runner import ACTIVE, active, folder_for, fingerprint, getlock, resources, stop
from domain import study
from perception.runner import media_files
from scripts.domain_camera import check as camera_check
from scripts.edge_study import PYTHON, environment, guard
from scripts.place_study import digest

BOOK = RUNS / "studies/domain_optics.json"
TYPES = ("palette_same", "palette_different", "new_same", "new_different", "table")
COLOR_SEED = 261227
TABLE = (0.38, 0.26, 0.16)
BASE_LIGHT = 900.0
MODULE = "scripts.domain_optics"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signature(base):
    files = media_files() | study.signature()
    for path in (
        "research/level4_optics.md",
        "scripts/domain_optics.py",
        "scripts/domain_camera.py",
    ):
        files[path] = digest(ROOT / path)
    return dict(
        files=files,
        source=base["sensors"],
        calibration=base["calibration"]["id"],
        seed=COLOR_SEED,
    )


def requested(source, cal, seed, n):
    return dict(
        mode="domain_media",
        task="domain_media",
        goal="가상 카메라 색상과 조명 진단",
        action="optics",
        source=source,
        calibration=cal,
        envs=n,
        seed=seed,
        iterations=5 * n,
        source_hash=digest(folder_for(source) / "measurements.npz"),
    )


def plan(seed, n):
    """Yield five color treatments per base pose in a reproducible order."""
    from domain.cases import PALETTE
    import numpy as np

    palette = [tuple(bytes.fromhex(row[1][1:])) for row in PALETTE]
    for index in range(n):
        rnd = np.random.default_rng(np.random.SeedSequence([COLOR_SEED, seed, index]))
        gain = float(rnd.uniform(0.30, 1.8))
        alpha = float(rnd.uniform())
        tint = [1 - 0.38 * alpha, 0.82, 0.62 + 0.38 * alpha]
        novel = []
        while len(novel) < 2:
            c = tuple(map(int, rnd.integers(0, 256, size=3)))
            if c not in palette + novel:
                novel.append(c)
        for t in TYPES:
            yield dict(
                pair=index,
                reference=2 * index + int(t in ("palette_different", "new_different")),
                kind=t,
                gain=gain,
                tint=tint,
                novel=novel,
            )


def design(cfg):
    from domain.cases import evaluation_data, rgb
    import numpy as np

    d = folder_for(cfg["source"])
    require(digest(d / "measurements.npz") == cfg["source_hash"], "changed reference")
    with np.load(d / "measurements.npz", allow_pickle=False) as raw:
        cases = raw["cases"]
        estimated = raw["observations"]
    ref = get(d / "config.json")
    require(
        cfg["seed"] == ref["seed"] and np.array_equal(evaluation_data(ref), cases),
        "wrong reference",
    )
    require(cfg["envs"] * 2 <= len(cases), "invalid requested count")
    require(np.all(cases[::2, :10] == cases[1::2, :10]), "unmatched reference scene")

    def linear(srgb):
        v = np.array(srgb) / 255.0
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).tolist()

    for p in plan(cfg["seed"], cfg["envs"]):
        j = p["reference"]
        row = cases[j]
        colors = p.pop("novel")
        if p["kind"].startswith("palette"):
            cube, box = [list(rgb(k)) for k in row[10:]]
        elif p["kind"].startswith("new"):
            cube = linear(colors[0])
            box = linear(colors[int(p["kind"] == "new_different")])
        else:
            cube = box = list(TABLE)
        yield p | dict(cube=cube, box=box), row, estimated[j]


def settings(display, item):
    # The source is immutable. Set the display attributes on the copy in this process.
    from pxr import Gf, UsdLux, UsdGeom
    import numpy as np

    stage = display.stage
    table = UsdGeom.Cube.Get(stage, "/World/Table").GetDisplayColorAttr().Get()[0]
    require(np.allclose(table, TABLE, atol=1e-6), "table changed")
    for attr_name, attr in display.colors.items():
        color = item["cube"] if attr_name == "Block" else item["box"]
        attr.Set([Gf.Vec3f(*color)])
        require(np.allclose(attr.Get()[0], color, atol=1e-6), "surface not applied")
    for light, power in (
        (UsdLux.DomeLight.Get(stage, "/World/Light"), 1.0),
        (UsdLux.DistantLight.Get(stage, "/World/Key"), 0.55),
    ):
        intensity = BASE_LIGHT * item["gain"] * power
        light.CreateColorAttr().Set(Gf.Vec3f(*item["tint"]))
        light.GetIntensityAttr().Set(intensity)
        require(
            np.allclose(light.GetColorAttr().Get(), item["tint"], atol=1e-6)
            and np.isclose(light.GetIntensityAttr().Get(), intensity),
            "light not applied",
        )


def image_data(depth, color):
    import numpy as np
    from perception.measure import measure

    patch = np.median(color[:64, :64, :3], axis=(0, 1))
    try:
        values, extra = measure(depth, color)
        estimates = values.tolist()
        error = ""
    except ValueError as problem:
        error = str(problem)
        estimates = extra = None
    return dict(
        table_rgb=patch.tolist(), measured=estimates, metadata=extra, error=error
    )


def render(folder, cfg):
    from simulation.run import launch

    app = launch()
    try:
        import numpy as np
        from perception.scene import Display
        from simulation.vision import save_png

        display = Display(app, folder, perceive=True)
        rows = []
        for i, (p, row, _) in enumerate(design(cfg)):
            if (folder / "STOP").exists():
                return
            put(
                folder / "progress.json",
                dict(
                    phase="새 표면색과 조명 촬영", iteration=i, total=cfg["iterations"]
                ),
            )
            display.set_scene(row)
            settings(display, p)
            color = display.snap(12 if i == 0 else 6)
            depth = np.asarray(display.depth.get_data()).squeeze().astype("f4")
            save_png(folder / f"rgb_{i:03d}.png", color)
            np.savez_compressed(folder / f"depth_{i:03d}.npz", axial=depth)
            if i == 0:
                save_png(folder / "preview.png", color)
            obs = image_data(depth, color)
            rows.append(p | obs)
            if i % 25 == 0:
                print(i, p["kind"], obs["table_rgb"], flush=True)
        require(len(rows) == cfg["iterations"], "missing images")
        put(folder / "observations.json", rows)
        put(
            folder / "result.json",
            dict(
                task="domain_media",
                synthetic=True,
                sensor_only=True,
                frames=len(rows),
                source=cfg["source"],
                failures=sum(bool(p["error"]) for p in rows),
            ),
        )
        put(
            folder / "progress.json",
            dict(phase="원본 색상과 깊이 검산", iteration=len(rows), total=len(rows)),
        )
    finally:
        app.close()


def inspect(folder, cfg):
    import numpy as np
    from PIL import Image
    from perception.measure import RES

    rows = get(folder / "observations.json")
    expected = list(design(cfg))
    r = get(folder / "result.json")
    require(
        r["sensor_only"]
        and r["source"] == cfg["source"]
        and len(expected) == r["frames"] == len(rows) == cfg["iterations"],
        "incomplete acquisition",
    )
    digests = []
    for i, ((item, _, _), record) in enumerate(zip(expected, rows)):
        with Image.open(folder / f"rgb_{i:03d}.png") as photo:
            color = np.array(photo.convert("RGB"))
        with np.load(folder / f"depth_{i:03d}.npz", allow_pickle=False) as raw:
            depth = raw["axial"]
        require(
            color.shape == (RES, RES, 3)
            and depth.shape == (RES, RES)
            and depth.dtype == np.float32,
            "bad image shape",
        )
        require(record == (item | image_data(depth, color)), "reconstruction changed")
        digests.append(hashlib.sha256(color.tobytes() + depth.tobytes()).hexdigest())
    require(len(set(digests)) == len(expected), "duplicated images")
    require(
        sum(bool(p["error"]) for p in rows) == r["failures"], "inconsistent failures"
    )
    return dict(
        verified=True,
        frames=len(rows),
        hashes=digests,
        data=digest(folder / "observations.json"),
    )


def supervise(key, fd):
    """Use the existing process guard and the same exclusive project lock as physics."""
    folder = folder_for(key)
    st = get(folder / "state.json")
    require(
        active() == key
        and os.fstat(fd).st_ino == (ACTIVE.parent / "job.lock").stat().st_ino
        and st["status"] == "queued"
        and st["mode"] == "domain_media",
        "unauthorized supervisor",
    )
    started = time.monotonic()
    st.update(status="running")
    put(folder / "state.json", st)
    peak = 0
    try:
        env = environment()
        for variable, sub in {
            "CUDA_CACHE_PATH": "cuda-sim",
            "__GL_SHADER_DISK_CACHE_PATH": "gl-sim",
            "XDG_CACHE_HOME": "cache-sim",
            "PYTHONPYCACHEPREFIX": "pycache-sim",
        }.items():
            (ACTIVE.parent / sub).mkdir(exist_ok=True)
            env[variable] = str(ACTIVE.parent / sub)
        for mode in ("capture", "audit"):
            if (folder / "STOP").exists():
                break
            proc = subprocess.Popen(
                [PYTHON, "-B", "-m", MODULE, mode, key],
                env=env,
                stdin=subprocess.DEVNULL,
                cwd=ROOT,
                pass_fds=(fd,),
                start_new_session=True,
            )
            peak = guard(proc, folder, started, peak)
        stopped = (folder / "STOP").exists()
        if not stopped:
            require(
                get(folder / "audit.json", {}).get("verified"), "incomplete recording"
            )
        st["status"] = "stopped" if stopped else "completed"
    except BaseException as exc:
        st.update(status="failed", error=str(exc)[:350])
        raise
    finally:
        put(
            folder / "state.json",
            st | dict(end=time.time(), peak_gpu_total_used_mib=peak),
        )


def start(cfg, design_signature):
    lock = getlock()
    require(lock is not None, "finish the active job first")
    with lock:
        s = resources()
        gpu = s.get("gpu")
        require(
            s["disk_gb"] >= 12 and gpu and gpu["total"] - gpu["used"] >= 5500,
            "insufficient disk or VRAM",
        )
        now = datetime.datetime.now().astimezone()
        key = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = folder_for(key)
        folder.mkdir(parents=True)
        put(folder / "config.json", cfg)
        put(
            folder / "state.json",
            dict(
                id=key,
                mode=cfg["mode"],
                status="queued",
                created=now.isoformat(timespec="seconds"),
                start=time.time(),
                error="",
            ),
        )
        put(folder / "versions.json", fingerprint() | dict(optics=design_signature))
        put(ACTIVE, dict(id=key))
        with (folder / "run.log").open("wb") as log:
            job = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    MODULE,
                    "supervise",
                    key,
                    str(lock.fileno()),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                pass_fds=(lock.fileno(),),
                start_new_session=True,
            )
        return key, job


def run(cfg, sig):
    key, proc = start(cfg, sig)
    print(key, flush=True)
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            stop(key)
        proc.wait()
        raise
    require(
        code == 0 and get(folder_for(key) / "state.json")["status"] == "completed",
        "see " + key,
    )
    return key


def evidence(key, cfg, sig):
    d = folder_for(key)
    require(
        get(d / "state.json")["status"] == "completed"
        and get(d / "versions.json")["optics"] == sig
        and get(d / "config.json") == cfg
        and get(d / "audit.json")["verified"],
        "invalid capture " + key,
    )
    return {
        p: digest(d / p)
        for p in (
            "state.json",
            "result.json",
            "versions.json",
            "config.json",
            "observations.json",
            "audit.json",
        )
    }


def verify_sources(base):
    from perception.audit import audit

    for key in (base["calibration"]["id"], *base["sensors"].values()):
        folder = folder_for(key)
        require(
            audit(folder) == get(folder / "audit.json"), "modified original camera data"
        )


def white_reference(cal):
    import numpy as np
    from PIL import Image

    folder = folder_for(cal)
    values = []
    for k in range(32):
        with Image.open(folder / f"rgb_{k:03d}.png") as im:
            values.append(np.median(np.array(im.convert("RGB"))[:64, :64], axis=(0, 1)))
    return np.median(values, axis=0)


def classification(row, refs, table):
    from perception.measure import classify
    import numpy as np

    rgb = row["metadata"]
    adjusted = {
        k: np.clip(
            np.asarray(rgb[k]) * table / np.maximum(1, row["table_rgb"]), 0, 255
        ).tolist()
        for k in ("cube_top_rgb", "rim_rgb")
    }
    return classify([rgb, adjusted], refs).tolist()


def hex_srgb(rgb):
    import numpy as np

    x = np.asarray(rgb)
    c = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return "#" + bytes(np.clip(c * 255, 0, 255).round().astype("uint8")).hex()


def detail(key, cfg, table, refs):
    import numpy as np
    from perception.measure import deviations

    d = folder_for(key)
    observations = get(d / "observations.json")
    for i, ((p, truth, reference), obs) in enumerate(zip(design(cfg), observations)):
        known = p["kind"].startswith("palette")
        line = dict(
            id=key,
            frame=i,
            scene_seed=cfg["seed"],
            source=cfg["source"],
            reference=p["reference"],
            pair=p["pair"],
            category=p["kind"],
            cube_srgb=hex_srgb(p["cube"]),
            tray_srgb=hex_srgb(p["box"]),
            gain=p["gain"],
            tint_red=p["tint"][0],
            tint_green=p["tint"][1],
            tint_blue=p["tint"][2],
            valid=int(not obs["error"]),
            error=obs["error"],
            identical=0,
            cube_true=int(truth[10]) if known else None,
            tray_true=int(truth[11]) if known else None,
        )
        if obs["measured"] is not None:
            v = np.array(obs["measured"], dtype="f4")
            err = np.abs(deviations(truth[None], v[None])[0])
            line["identical"] = int(np.array_equal(v, reference))
            line.update(
                dict(
                    zip(
                        (
                            "side_mm",
                            "width_mm",
                            "depth_mm",
                            "rim_mm",
                            "xy_mm",
                            "yaw_deg",
                        ),
                        err,
                    )
                )
            )
            if known:
                raw, adjusted = classification(obs, refs, table)
                line.update(
                    cube_raw=raw[0],
                    tray_raw=raw[1],
                    cube_balanced=adjusted[0],
                    tray_balanced=adjusted[1],
                )
        yield line


def aggregate(rows):
    import numpy as np

    def metric(name, op):
        return float(op([r[name] for r in rows if r["valid"]])) if count else None

    count = sum(r["valid"] for r in rows)
    result = dict(
        images=len(rows),
        valid=count,
        identical=sum(r["identical"] for r in rows),
        gain_min=min(r["gain"] for r in rows),
        gain_max=max(r["gain"] for r in rows),
    )
    for col in ("side_mm", "width_mm", "depth_mm", "rim_mm", "xy_mm", "yaw_deg"):
        result[col + "_mean"] = metric(col, np.mean)
        result[col + "_max"] = metric(col, np.max)
    palette = [r for r in rows if r["cube_true"] is not None]
    result["known"] = len(palette)
    for name in ("cube", "tray"):
        for ver in ("raw", "balanced"):
            result[name + "_" + ver + "_correct"] = (
                sum(r.get(name + "_" + ver) == r[name + "_true"] for r in palette)
                if palette
                else None
            )
    return result


def report(base, book, verify):
    from scripts.domain_report import written, budget_row

    if verify:
        verify_sources(base)
    cal = base["calibration"]["id"]
    table = white_reference(cal)
    refs = get(folder_for(cal) / "colors.json")
    data = []
    cost = []
    for name, src in base["sensors"].items():
        key = book["runs"][name]
        cfg = requested(src, cal, int(name), 64)
        require(
            book["hashes"][name] == evidence(key, cfg, book["signature"]),
            "report source changed",
        )
        d = folder_for(key)
        if verify:
            require(
                inspect(d, cfg) == get(d / "audit.json"), "recording no longer matches"
            )
        data.extend(detail(key, cfg, table, refs))
        cost.append(budget_row("optics", name, key))
    require(
        len(data) == 640
        and len(set((r["scene_seed"], r["pair"]) for r in data)) == 128,
        "invalid paired set",
    )
    results = [
        dict(category=category)
        | aggregate([r for r in data if r["category"] == category])
        for category in TYPES
    ]
    totals = aggregate(data)
    files = ROOT / "research"
    with TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
        out = Path(tmp) if verify else files
        written(out, "optics", results)
        written(out, "optics_cases", data)
        summary = dict(
            verified=True,
            source=base["sensors"],
            runs=book["runs"],
            reference_rgb=table.tolist(),
            budget=cost,
            groups=results,
            total=totals,
            tables={
                name: digest(out / name)
                for name in ("domain_optics.csv", "domain_optics_cases.csv")
            },
        )
        put(out / "domain_optics.json", summary)
        if verify:
            for f in out.iterdir():
                require(
                    digest(f) == digest(files / f.name), "different report " + f.name
                )
    print(totals, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pilot", "collect", "report", "verify"])
    cmd = p.parse_args().mode
    base = get(study.BOOK)
    require(
        base["plan"] == study.PLAN and base["files"] == study.signature(),
        "different base study",
    )
    camera_check(base)
    sig = signature(base)
    cal = sig["calibration"]
    if cmd == "pilot":
        run(requested(cal, cal, 39468, 4), sig)
        return
    with BOOK.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        book = get(BOOK, dict(signature=sig, runs={}, hashes={}))
        require(book["signature"] == sig, "changed optics study")
        if cmd == "collect":
            for name, source in base["sensors"].items():
                cfg = requested(source, cal, int(name), 64)
                key = book["runs"].get(name)
                if not key:
                    put(BOOK, book)
                    key = run(cfg, sig)
                    book["runs"][name] = key
                hashes = evidence(key, cfg, sig)
                require(book["hashes"].get(name, hashes) == hashes, "different results")
                book["hashes"][name] = hashes
                put(BOOK, book)
                print(name, key, "verified", flush=True)
        else:
            report(base, book, cmd == "verify")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "supervise":
        supervise(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] in ("capture", "audit"):
        key = sys.argv[2]
        folder = folder_for(key)
        cfg = get(folder / "config.json")
        require(
            active() == key
            and get(folder / "state.json")["status"] == "running"
            and cfg["action"] == "optics"
            and not (folder / "audit.json").exists(),
            "use dedicated supervisor",
        )
        require(
            get(folder / "versions.json")["optics"] == signature(get(study.BOOK)),
            "different settings",
        )
        try:
            if sys.argv[1] == "capture":
                require(not (folder / "result.json").exists(), "fresh study only")
                render(folder, cfg)
            else:
                put(folder / "audit.json", inspect(folder, cfg))
        except Exception:
            (folder / "error.txt").write_text(traceback.format_exc())
            raise
    else:
        main()
