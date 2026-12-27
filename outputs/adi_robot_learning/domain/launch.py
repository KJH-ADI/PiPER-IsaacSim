"""Registry and single GPU/resource lock shared by the domain CLI and local dashboard."""

import datetime
import os
import sys
import subprocess
import time
import uuid
from records import ROOT, get, put
from runner import getlock, resources, folder_for, ACTIVE, fingerprint, active
from scripts.edge_study import PYTHON, environment, guard
from scripts.place_study import digest, study_hashes


def hashes():
    files = [ROOT / "configs/domain.json", *sorted((ROOT / "domain").glob("*.py"))]
    return study_hashes() | {str(p.relative_to(ROOT)): digest(p) for p in files}


def launch(cfg):
    from .config import validate

    return _start(validate(cfg))


def _start(cfg):
    """Launch an already checked CLI request or a fixed, internal experiment."""
    lock = getlock()
    if lock is None:
        raise ValueError("이미 실행 중인 실험이 있습니다.")
    with lock:
        sysinfo = resources()
        gpu = sysinfo["gpu"]
        if sysinfo["disk_gb"] < 12 or not gpu or gpu["total"] - gpu["used"] < 4500:
            raise ValueError("디스크 12 GiB 및 GPU 여유 4500 MiB 이상인지 확인하세요.")
        now = datetime.datetime.now().astimezone()
        key = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = folder_for(key)
        folder.mkdir(parents=True)
        state = dict(
            id=key,
            mode="domain",
            created=now.isoformat(timespec="seconds"),
            status="queued",
            start=time.time(),
            error="",
        )
        put(folder / "state.json", state)
        put(folder / "config.json", cfg)
        put(folder / "versions.json", fingerprint() | {"domain": hashes()})
        put(ACTIVE, dict(id=key))
        with (folder / "run.log").open("wb") as log:
            job = subprocess.Popen(
                [sys.executable, "-B", "-m", "domain.launch", key, str(lock.fileno())],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
                start_new_session=True,
            )
        return key, job


def supervise(key, fd):
    folder = folder_for(key)
    if active() != key or not os.fstat(fd):
        raise ValueError("use domain CLI")
    state = get(folder / "state.json")
    if state["status"] != "queued" or state["mode"] != "domain":
        raise ValueError("fresh job required")
    state.update(status="running")
    put(folder / "state.json", state)
    started = time.monotonic()
    peak = 0
    try:
        job = subprocess.Popen(
            [PYTHON, "-B", "-m", "domain.worker", key],
            cwd=ROOT,
            env=environment(),
            stdin=subprocess.DEVNULL,
            pass_fds=(fd,),
            start_new_session=True,
        )
        peak = guard(job, folder, started, peak)
        if not (folder / "STOP").exists() and (folder / "result.json").exists():
            audit = subprocess.Popen(
                [PYTHON, "-B", "-m", "domain.audit", key],
                cwd=ROOT,
                env=environment(),
                stdin=subprocess.DEVNULL,
                pass_fds=(fd,),
                start_new_session=True,
            )
            peak = guard(audit, folder, started, peak)
            if not (folder / "STOP").exists() and not get(
                folder / "audit.json", {}
            ).get("verified"):
                raise RuntimeError("missing audit")
        state["status"] = "stopped" if (folder / "STOP").exists() else "completed"
        if state["status"] == "completed" and not (folder / "result.json").is_file():
            raise RuntimeError("missing result")
    except BaseException as exc:
        state.update(status="failed", error=str(exc)[:350])
        raise
    finally:
        put(
            folder / "state.json",
            state | dict(end=time.time(), peak_gpu_total_used_mib=peak),
        )


if __name__ == "__main__":
    supervise(sys.argv[1], int(sys.argv[2]))
