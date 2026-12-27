"""Local run registry and process supervisor. Only fixed simulation entry points."""

import datetime, fcntl, hashlib, json, math, os, re, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path
from records import ROOT, RUNS, get, put

DEFAULTS = get(ROOT / "configs/default.json")
BOUNDS = {
    "place_version": (1, 3),
    "batches": (1, 8),
    "replay_index": (0, 1023),
    "cube_x": (0.26, 0.36),
    "cube_y": (-0.18, -0.09),
    "size": (0.03, 0.05),
    "yaw": (-40, 40),
    "mass": (0.01, 0.06),
    "friction": (0.4, 1.3),
    "width": (0.055, 0.09),
    "light": (300, 2000),
    "tray_x": (0.25, 0.36),
    "tray_y": (0.10, 0.20),
    "span_mm": (12, 32),
    "envs": (4, 128),
    "iterations": (1, 100),
    "lr": (0.0001, 0.01),
    "seed": (0, 999999),
    "reach": (0, 8),
    "grasp": (0, 8),
    "lift": (0, 8),
    "rounds": (2, 4),
}
MODES = ("scene", "pick", "train", "autorl", "resume", "evaluate", "probe", "render")
RUNTIME = ROOT / ".runtime"
ACTIVE = RUNTIME / "active.json"
PENDING = ("queued", "running", "stopping")
ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{6}")


def folder_for(key):
    if not isinstance(key, str) or not ID.fullmatch(key) or (RUNS / key).is_symlink():
        raise ValueError("올바른 실험 ID가 필요합니다.")
    return RUNS / key


def validated(data):
    if not isinstance(data, dict) or set(data) - set(DEFAULTS):
        raise ValueError("허용되지 않은 설정입니다.")
    c = DEFAULTS | data
    if c["split"] not in ("probe", "test") or c["suite"] not in ("all", "policy"):
        raise ValueError("평가 조건을 확인하세요.")
    if c["task"] not in ("lift", "place") or c["randomization"] not in (
        "xy_yaw",
        "xy",
        "yaw",
        "fixed",
    ):
        raise ValueError("지원하지 않는 과제 또는 무작위화 방식입니다.")
    if c["mode"] == "probe":
        c["task"] = "place"
    if c["mode"] == "autorl" and c["task"] == "place":
        raise ValueError("트레이 과제에서는 PPO 학습을 선택하세요.")
    if c["mode"] not in MODES or c["search"] not in ("reward", "lr"):
        raise ValueError("지원하지 않는 실험입니다.")
    if not isinstance(c["goal"], str) or not 1 <= len(c["goal"].strip()) <= 120:
        raise ValueError("목표는 1~120자로 작성하세요.")
    for key, (low, high) in BOUNDS.items():
        v = c[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError(f"{key} 범위 {low} ~ {high}를 확인하세요.")
        if (
            key
            in (
                "seed",
                "iterations",
                "envs",
                "rounds",
                "span_mm",
                "place_version",
                "batches",
                "replay_index",
            )
            and type(v) != int
        ):
            raise ValueError(f"{key}에는 정수를 입력하세요.")
    if c["mode"] == "render":
        src = folder_for(c["source"])
        for filename in ("episodes.json", "replay.npz", "result.json", "config.json"):
            path = src / filename
            if not path.is_file() or path.is_symlink():
                raise ValueError("저장된 이송 평가 기록이 필요합니다.")
        prior = get(src / "result.json")
        if prior.get("task") != "place" or prior.get("split") not in (
            "probe",
            "test",
            "development",
        ):
            raise ValueError("트레이 이송 기록을 선택하세요.")
        if c["replay_index"] >= prior["episodes"]:
            raise ValueError("기록에 없는 에피소드입니다.")
        c["task"] = "place"
        c["place_version"] = get(src / "config.json").get("place_version", 1)
    elif c["mode"] in ("evaluate", "resume"):
        src = folder_for(c["source"])
        required = "best.pt" if c["mode"] == "evaluate" else "last.pt"
        if not (src / required).is_file() or (src / required).is_symlink():
            raise ValueError(f"{required} 파일이 없습니다. 학습을 먼저 실행하세요.")
        prev = get(src / "config.json")
        c["task"] = prev.get("task", "lift")
        c["place_version"] = prev.get("place_version", 1)
        if c["mode"] == "evaluate" and c["task"] == "place":
            c["randomization"] = prev.get("randomization", "xy_yaw")
            if c["replay_index"] >= c["envs"] * c["batches"]:
                raise ValueError("재생 번호는 전체 평가 수보다 작아야 합니다.")
        if c["mode"] == "resume":
            c["randomization"] = prev.get("randomization", "xy_yaw")
            for k in ("seed", "envs", "lr", "grasp", "lift", "reach"):
                c[k] = prev[k]
            c["span_mm"] = prev.get("span_mm", 12)
            # Candidate-specific parameters may differ from the original search baseline.
            latest = get(src / "last_meta.json", {})
            if not latest and prev.get("mode") == "autorl":
                rows = sorted(src.glob("round_*/params.json"))
                if rows:
                    latest = {"params": get(rows[-1])}
            for k in ("lr", "grasp", "lift", "reach"):
                if k in latest.get("params", {}):
                    c[k] = latest["params"][k]
    else:
        c["source"] = ""
    if c["mode"] in ("train", "autorl") and not sum(
        c[k] for k in ("reach", "grasp", "lift")
    ):
        raise ValueError("보상 가중치를 하나 이상 양수로 지정하세요.")
    if c["task"] == "place" and c["goal"] == DEFAULTS["goal"]:
        c["goal"] = "큐브를 집어 트레이에 놓기"
    return c


def resources():
    gpu = {}
    try:
        info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        name, used, total, util = info.splitlines()[0].split(", ")
        gpu = dict(name=name, used=int(used), total=int(total), util=int(util))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    m = {
        s.split(":")[0]: int(s.split()[1]) / 2**20
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith(("MemTotal:", "MemAvailable:"))
    }
    return dict(
        gpu=gpu,
        ram=dict(total=m["MemTotal"], used=m["MemTotal"] - m["MemAvailable"]),
        disk_gb=round(shutil.disk_usage(ROOT).free / 2**30, 1),
    )


def getlock():
    RUNTIME.mkdir(exist_ok=True)
    handle = (RUNTIME / "job.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def active():
    lock = getlock()
    if lock is None:
        return get(ACTIVE, {}).get("id")
    lock.close()
    return None


def launch(raw):
    c = validated(raw)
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
        out = folder_for(key)
        out.mkdir(parents=True)
        put(out / "config.json", c)
        put(
            out / "state.json",
            dict(
                id=key,
                created=now.isoformat(timespec="seconds"),
                mode=c["mode"],
                status="queued",
                start=time.time(),
                error="",
            ),
        )
        put(ACTIVE, dict(id=key))
        with (out / "run.log").open("wb") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "runner.py"),
                    key,
                    str(lock.fileno()),
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
    return key, proc


def stop(key):
    if not key or active() != key:
        raise ValueError("현재 실행 중인 실험 ID를 확인하세요.")
    (folder_for(key) / "STOP").touch()


def info(out, current):
    state = get(out / "state.json")
    if not state:
        return None
    state["elapsed"] = round(state.get("end", time.time()) - state["start"], 2)
    state["config"] = get(out / "config.json", {})
    state["result"] = get(out / "result.json", {})
    state["progress"] = get(out / "progress.json", get(out / "sim_status.json", {}))
    if state["status"] in PENDING:
        if out.name != current:
            state.update(
                status="failed",
                error="작업 프로세스가 중단됐습니다. last.pt가 있으면 이어서 학습하세요.",
            )
        elif (out / "STOP").exists():
            state["status"] = "stopping"
    state["files"] = sorted(
        p.name
        for p in out.iterdir()
        if p.is_file()
        and not p.is_symlink()
        and p.suffix
        in (
            ".mp4",
            ".csv",
            ".json",
            ".jsonl",
            ".pt",
            ".png",
            ".npz",
            ".log",
            ".txt",
            ".npy",
            ".usda",
        )
    )
    rows = []
    if (out / "metrics.jsonl").is_file():
        for line in (out / "metrics.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    state["metrics"] = rows
    return state


def state():
    current = active()
    jobs = []
    for path in sorted(RUNS.glob("*"), reverse=True):
        if (
            ID.fullmatch(path.name)
            and not path.is_symlink()
            and (data := info(path, current))
        ):
            jobs.append(data)
    return dict(
        active=current,
        defaults=DEFAULTS,
        runs=jobs,
        docs=sorted(x.name for x in (ROOT / "docs").glob("*.md")),
        **resources(),
    )


def fingerprint():
    files = {}
    for sub in (
        "simulation",
        "evaluation",
        "training",
        "autorl",
        "scripts",
        "configs",
        ".",
    ):
        for p in (ROOT / sub).iterdir():
            if p.is_file() and p.suffix in (".py", ".json", ".sh"):
                files[str(p.relative_to(ROOT))] = hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()

    def rev(folder):
        ret = subprocess.run(
            [
                "git",
                "-c",
                "safe.directory=" + str(folder),
                "-C",
                str(folder),
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
        )
        return ret.stdout.strip()

    kit = Path("/opt/isaacsim/current")
    packages = sorted(
        p.name[:-10]
        for p in (kit / "kit/python/lib/python3.12/site-packages").glob("*.dist-info")
    )
    return dict(
        sim=(kit / "VERSION").read_text(),
        lab=rev(Path("/opt/isaaclab/current").resolve()),
        git=rev(ROOT),
        host_python=sys.version,
        kernel=os.uname().release,
        kit_packages=packages,
        sha256=files,
        resources=resources(),
    )


def supervise(key, fd):
    out = folder_for(key)
    s = get(out / "state.json")
    put(out / "state.json", s | dict(status="running"))
    started = time.monotonic()
    peak = 0
    try:
        put(out / "versions.json", fingerprint())
        modules = (
            ["simulation.run"] if s["mode"] in ("scene", "pick") else ["training.run"]
        )
        if s["mode"] == "render":
            modules = ["simulation.replay"]
        if s["mode"] == "evaluate":
            modules.append("simulation.replay")
        for module in modules:
            if (out / "STOP").exists():
                break
            if module == "simulation.replay":
                put(out / "progress.json", dict(phase="평가 궤적 렌더링"))
            with subprocess.Popen(
                [str(ROOT / "scripts/kit.sh"), module, str(out)],
                start_new_session=True,
                pass_fds=(fd,),
            ) as child:
                reason = ""
                request = None
                while child.poll() is None:
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    if child.poll() is not None:
                        break
                    sysinfo = resources()
                    gpu = sysinfo["gpu"]
                    peak = max(peak, gpu.get("used", 0))
                    if sysinfo["disk_gb"] < 8 or (
                        gpu and gpu["total"] - gpu["used"] < 650
                    ):
                        reason = "자원 부족으로 중단했습니다. 환경 수와 GPU·디스크 여유를 확인하세요."
                    if time.monotonic() - started > 1200:
                        reason = "실험당 20분 제한에 도달했습니다."
                    if reason or (out / "STOP").exists():
                        request = request or time.monotonic()
                        (out / "STOP").touch()
                        if time.monotonic() - request > 25:
                            # Only the process group created for this exact run.
                            try:
                                os.killpg(
                                    child.pid,
                                    signal.SIGKILL
                                    if time.monotonic() - request > 33
                                    else signal.SIGTERM,
                                )
                            except ProcessLookupError:
                                pass
                if reason:
                    raise RuntimeError(reason)
                if (out / "STOP").exists():
                    break
                if (
                    child.returncode
                    or not (out / "result.json").is_file()
                    or (out / "error.txt").exists()
                    or get(out / "result.json", {}).get("error_type")
                    or (
                        module == "simulation.replay"
                        and not get(out / "render.json", {}).get("success")
                    )
                ):
                    error = get(out / "result.json", {}).get("failure")
                    if module == "simulation.replay":
                        error = get(out / "render.json", {}).get("failure")
                    if (out / "error.txt").is_file():
                        error = (out / "error.txt").read_text().strip().splitlines()[-1]
                    raise RuntimeError(
                        f"{module} · {error or child.returncode} · run.log의 마지막 오류와 장치 여유를 확인하세요."
                    )
        s["status"] = "stopped" if (out / "STOP").exists() else "completed"
    except Exception as exc:
        s.update(status="failed", error=str(exc)[:400])
    finally:
        put(out / "state.json", s | dict(end=time.time(), peak_gpu_total_used_mib=peak))
    return 1 if s["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(supervise(sys.argv[1], int(sys.argv[2])))
