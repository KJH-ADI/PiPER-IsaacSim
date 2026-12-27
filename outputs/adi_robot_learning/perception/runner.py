"""Resource bounded local synthetic camera and replay jobs. No hardware API."""

import argparse
import datetime
import os
import subprocess
import sys
import time
import uuid
from records import ROOT, get, put
from runner import ACTIVE, active, fingerprint, folder_for, getlock, resources, stop
from scripts.edge_study import guard, environment, PYTHON
from scripts.place_study import digest
from domain.config import VERSION


def media_files():
    paths = sorted((ROOT / "perception").glob("*.py")) + [
        ROOT / p
        for p in ("domain/cases.py", "domain/fixtures.py", "configs/domain.json")
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def replay_request(key, group, index):
    source = folder_for(key)
    result = get(source / "result.json", {})
    audit = get(source / "audit.json", {})
    if (
        get(source / "state.json", {}).get("status") != "completed"
        or not audit.get("verified")
        or result.get("evaluation") != VERSION
    ):
        raise ValueError("검증된 물성 실험을 고르세요.")
    groups = result.get("groups", [])
    if type(group) != int or not 0 <= group < len(groups):
        raise ValueError("비교군을 확인하세요.")
    g = groups[group]
    if type(index) != int or not 0 <= index < g["episodes"]:
        raise ValueError("에피소드 번호를 확인하세요.")
    p = source / f"stage_{group:03d}.npz"
    if (
        g["stem"] != p.stem
        or p.is_symlink()
        or audit["groups"][group]["sha256"] != digest(p)
    ):
        raise ValueError("원래 물리 기록과 일치하지 않습니다.")
    return dict(
        action="movie",
        source=key,
        group=group,
        index=index,
        sha256=digest(p),
        goal="크기·물성 이송 재생",
        iterations=85,
        seed=get(source / "config.json")["seed"],
    )


def camera_request(seed, n, calibration=""):
    if (
        type(seed) != int
        or not 0 <= seed <= 999999
        or type(n) != int
        or n not in (16, 32, 64, 128)
    ):
        raise ValueError("invalid camera job")
    if calibration:
        p = folder_for(calibration)
        if (
            get(p / "state.json", {}).get("status") != "completed"
            or not get(p / "result.json", {}).get("calibration")
            or (p / "colors.json").is_symlink()
        ):
            raise ValueError("missing color calibration")
    return dict(
        action="sense",
        source="",
        calibration=calibration,
        goal="가상 RGB-D 치수 관측",
        iterations=n,
        envs=n,
        profile="standard",
        seed=seed,
        split="vision",
    )


def launch(request):
    lock = getlock()
    if lock is None:
        raise ValueError("진행 중인 실험을 먼저 마치세요.")
    with lock:
        res = resources()
        gpu = res["gpu"]
        if res["disk_gb"] < 12 or not gpu or gpu["total"] - gpu["used"] < 5500:
            raise ValueError("디스크 12 GiB 및 GPU 여유 5500 MiB가 필요합니다.")
        now = datetime.datetime.now().astimezone()
        key = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        out = folder_for(key)
        out.mkdir(parents=True)
        cfg = dict(mode="domain_media", task="domain_media", **request)
        state = dict(
            id=key,
            mode=cfg["mode"],
            status="queued",
            created=now.isoformat(timespec="seconds"),
            start=time.time(),
            error="",
        )
        put(out / "config.json", cfg)
        put(out / "state.json", state)
        put(out / "versions.json", fingerprint() | dict(perception=media_files()))
        put(ACTIVE, {"id": key})
        with (out / "run.log").open("wb") as log:
            job = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "perception.runner",
                    "supervise",
                    key,
                    str(lock.fileno()),
                ],
                cwd=ROOT,
                pass_fds=(lock.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return key, job


def supervise(key, fd):
    folder = folder_for(key)
    st = get(folder / "state.json")
    if (
        active() != key
        or os.fstat(fd).st_ino != (ACTIVE.parent / "job.lock").stat().st_ino
        or st["status"] != "queued"
        or st["mode"] != "domain_media"
    ):
        raise ValueError("use runner")
    st.update(status="running")
    put(folder / "state.json", st)
    began = time.monotonic()
    peak = 0
    try:
        env = environment()
        for key_name, new in {
            "CUDA_CACHE_PATH": "cuda-sim",
            "__GL_SHADER_DISK_CACHE_PATH": "gl-sim",
            "XDG_CACHE_HOME": "cache-sim",
            "PYTHONPYCACHEPREFIX": "pycache-sim",
        }.items():
            sub = ACTIVE.parent / new
            sub.mkdir(exist_ok=True)
            env[key_name] = str(sub)
        for module in ("perception.worker", "perception.audit"):
            if (folder / "STOP").exists():
                break
            proc = subprocess.Popen(
                [PYTHON, "-B", "-m", module, key],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                pass_fds=(fd,),
                start_new_session=True,
            )
            peak = guard(proc, folder, began, peak)
        if not (folder / "STOP").exists() and not get(folder / "audit.json", {}).get(
            "verified"
        ):
            raise ValueError("incomplete media")
        st["status"] = "stopped" if (folder / "STOP").exists() else "completed"
    except BaseException as e:
        st.update(status="failed", error=str(e)[:350])
        raise
    finally:
        put(
            folder / "state.json",
            st | dict(end=time.time(), peak_gpu_total_used_mib=peak),
        )


def wait(request):
    key, job = launch(request)
    print(key, flush=True)
    try:
        rc = job.wait()
    except KeyboardInterrupt:
        if job.poll() is None:
            stop(key)
        job.wait()
        raise
    if rc or get(folder_for(key) / "state.json")["status"] != "completed":
        raise RuntimeError("see " + key)
    return key


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "supervise":
        supervise(sys.argv[2], int(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        sub = parser.add_subparsers(dest="mode", required=True)
        film = sub.add_parser("movie")
        film.add_argument("source")
        film.add_argument("group", type=int)
        film.add_argument("index", type=int)
        sense = sub.add_parser("sense")
        sense.add_argument("--seed", type=int, default=39468)
        sense.add_argument("--envs", type=int, default=32)
        sense.add_argument("--calibration", default="")
        a = parser.parse_args()
        wait(
            replay_request(a.source, a.group, a.index)
            if a.mode == "movie"
            else camera_request(a.seed, a.envs, a.calibration)
        )
