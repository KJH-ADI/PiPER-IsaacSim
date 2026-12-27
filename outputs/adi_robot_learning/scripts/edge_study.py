"""Resource-bounded supplement to the immutable Level 3 study. CLI only."""

import argparse
import datetime
import os
import subprocess
import signal
import time
import uuid

from records import ROOT, RUNS, get, put
from runner import (
    ACTIVE,
    RUNTIME,
    fingerprint,
    folder_for,
    getlock,
    resources,
    validated,
)
from .place_study import PLAN, design, verified, study_hashes

PYTHON = "/opt/isaacsim/current/python.sh"


def ensure_models():
    book = get(RUNS / "studies/level3.json")
    report = get(ROOT / "research/placement_summary.json", {})
    if (
        not report.get("verified")
        or report.get("test_ids") != book["test"]
        or report.get("train_ids") != book["train"]
    ):
        raise ValueError("본시험 통계와 검증을 먼저 완료하세요.")
    hashes = study_hashes()
    if book["files"] != hashes or book["plan"] != PLAN or len(book["test"]) != 20:
        raise ValueError("본시험 설정을 확인하세요.")
    for tag, cfg in design():
        if verified(book["train"][tag], cfg, hashes) != book["models"][tag]:
            raise ValueError("선정 모델 확인 실패")
    return book


def environment():
    env = os.environ.copy()
    for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "PYTHONEXE"):
        env.pop(k, None)
    env.update(
        PYTHONPATH=f"{ROOT}:/opt/isaaclab/current/source/isaaclab_teleop",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        OMNI_KIT_DISABLE_TELEMETRY="1",
    )
    for key, sub in {
        "TMPDIR": "tmp",
        "WARP_CACHE_PATH": "warp",
        "CUDA_CACHE_PATH": "cuda-lab",
        "__GL_SHADER_DISK_CACHE_PATH": "gl-lab",
        "XDG_CACHE_HOME": "cache-lab",
        "PYTHONPYCACHEPREFIX": "pycache-lab",
    }.items():
        path = RUNTIME / sub
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def signal_worker(job, sig):
    # python.sh spawns the Kit process as a child. Each job owns a fresh session.
    if job.poll() is not None:
        return
    try:
        if os.getpgid(job.pid) != job.pid:
            raise RuntimeError("expected the dedicated simulator process group")
        os.killpg(job.pid, sig)
    except ProcessLookupError:
        pass


def guard(job, folder, started, peak):
    try:
        while job.poll() is None:
            try:
                job.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sysinfo = resources()
                gpu = sysinfo["gpu"]
                peak = max(peak, gpu.get("used", 0))
                reason = None
                if sysinfo["disk_gb"] < 8 or (gpu and gpu["total"] - gpu["used"] < 650):
                    reason = "disk or VRAM threshold"
                if time.monotonic() - started > 1200:
                    reason = "20 min budget"
                if reason or (folder / "STOP").exists():
                    (folder / "STOP").touch()
                    try:
                        job.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        pass  # finally handles the dedicated group
                    if reason:
                        raise RuntimeError(reason)
                    return peak
        if job.returncode or (folder / "error.txt").is_file():
            raise RuntimeError(f"worker {job.returncode}, see run.log")
        return peak
    finally:
        if job.poll() is None:
            signal_worker(job, signal.SIGTERM)
            try:
                job.wait(timeout=8)
            except subprocess.TimeoutExpired:
                signal_worker(job, signal.SIGKILL)
                job.wait()


def run(lock, full_turn_seed=None):
    book = ensure_models()
    sysinfo = resources()
    gpu = sysinfo["gpu"]
    if sysinfo["disk_gb"] < 12 or not gpu or gpu["total"] - gpu["used"] < 4500:
        raise ValueError("disk or VRAM threshold")
    full_turn = full_turn_seed is not None
    if full_turn:
        from .turn_study import GROUPS, signature

        extra = signature()
    now = datetime.datetime.now().astimezone()
    key = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    folder = folder_for(key)
    folder.mkdir()
    cfg = validated(
        dict(
            mode="probe",
            task="place",
            envs=128,
            seed=full_turn_seed if full_turn else 402126,
            iterations=GROUPS if full_turn else 46,
            goal="360° 큐브 회전과 대칭 처리"
            if full_turn
            else "작업 범위 가장자리와 관측 오차",
        )
    )
    state = dict(
        id=key,
        mode="probe",
        edge_probe=not full_turn,
        turn_probe=full_turn,
        created=now.isoformat(timespec="seconds"),
        status="running",
        start=time.time(),
        error="",
    )
    for file, body in (
        ("config", cfg),
        ("manifest", book),
        ("versions", fingerprint()),
        ("state", state),
    ):
        put(folder / (file + ".json"), body)
    if full_turn:
        put(folder / "turn_files.json", extra)
    put(ACTIVE, dict(id=key))
    print(key, flush=True)
    peak = 0
    started = time.monotonic()
    try:
        with (folder / "run.log").open("wb") as log:
            for module in (
                "scripts.edge_worker",
                "scripts.turn_audit" if full_turn else "scripts.edge_audit",
            ):
                if (folder / "STOP").exists():
                    break
                job = subprocess.Popen(
                    [PYTHON, "-B", "-m", module, key],
                    cwd=ROOT,
                    env=environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                    start_new_session=True,
                )
                peak = guard(job, folder, started, peak)
                if (
                    not (folder / "STOP").exists()
                    and not (folder / "result.json").is_file()
                ):
                    raise RuntimeError("missing result")
        state["status"] = "stopped" if (folder / "STOP").exists() else "completed"
        if state["status"] == "completed" and not get(folder / "audit.json", {}).get(
            "verified"
        ):
            raise RuntimeError("unverified results, see run.log")
    except BaseException as exc:
        state.update(status="failed", error=str(exc)[:350])
        raise
    finally:
        put(
            folder / "state.json",
            state | dict(end=time.time(), peak_gpu_total_used_mib=peak),
        )
    print(key, state["status"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "plan"])
    if p.parse_args().mode == "plan":
        print(
            "research/level3_edge_protocol.md · 46 × 128 · 5,888 episodes · 20 min max"
        )
        return
    lock = getlock()
    if lock is None:
        raise RuntimeError("먼저 진행 중인 실험을 마치세요.")
    with lock:
        run(lock)


if __name__ == "__main__":
    main()
