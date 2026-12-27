"""Launch with Isaac Sim Python from the project root. No physical interface."""

import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = dict(
    cube_x=0.3,
    cube_y=-0.13,
    size=0.04,
    yaw=0,
    mass=0.025,
    friction=0.9,
    tray_x=0.3,
    tray_y=0.13,
    light=900,
    width=0.07,
)


def config(raw):
    cfg = {key: float(raw.get(key, val)) for key, val in DEFAULT.items()}
    if not all(math.isfinite(value) for value in cfg.values()):
        raise ValueError("nonfinite_config")
    if not (
        0 < cfg["size"] < 0.12
        and 0 < cfg["mass"] <= 2
        and 0 < cfg["width"] <= 0.09
        and 0 <= cfg["friction"] <= 4
        and 0 < cfg["light"] <= 10000
    ):
        raise ValueError("invalid_physical_quantity")
    if raw.get("mode") not in ("scene", "pick"):
        raise ValueError("mode must be scene or pick")
    cfg["mode"] = raw["mode"]
    cfg["seed"] = int(raw.get("seed", 7))
    return cfg


def atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    )
    temp.replace(path)


class Halt(Exception):
    """Stop requested or physical conditions were not satisfied."""


def launch():
    runtime = ROOT / ".runtime" / "kit-sim-warm"
    runtime.mkdir(exist_ok=True, parents=True)
    sys.argv = [
        sys.argv[0],
        "--portable-root",
        str(runtime),
        "--/app/enableTelemetry=false",
        "--/telemetry/enableAnonymousData=false",
        "--/telemetry/enableAnonymousAppName=false",
        "--/isaac/startup/ros_bridge_extension=",
    ]
    from isaacsim import SimulationApp

    return SimulationApp(
        dict(
            headless=True,
            multi_gpu=False,
            limit_cpu_threads=8,
            create_new_stage=True,
            width=960,
            height=640,
        )
    )


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m simulation.run ABS_RUN_DIR")
    out = Path(sys.argv[1]).resolve(strict=True)
    if not out.is_relative_to(ROOT) or out == ROOT:
        raise SystemExit("Choose a fresh experiment directory inside this project.")
    if (out / "result.json").exists() or (out / "scene.usda").exists():
        raise SystemExit("Existing experiment. Choose a new run directory.")
    start = time.monotonic()
    result = dict(
        success=False,
        lift_success=False,
        drop=False,
        failure=None,
        duration_s=0.0,
        simulation_only=True,
        source="Isaac Sim 6 / PhysX",
        frames=0,
    )
    app = None
    exit_code = 0

    def status(phase):
        if (out / "STOP").exists():
            raise Halt("stopped")
        result["phase"] = phase
        atomic(out / "sim_status.json", result)
        print("PHASE", phase, flush=True)

    try:
        cfg = config(json.loads((out / "config.json").read_text()))
        result["mode"] = cfg["mode"]
        status("startup")
        app = launch()
        from .episode import run

        run(app, cfg, out, result, status)
    except Halt as exc:
        result.update(failure=str(exc), success=False, stopped=str(exc) == "stopped")
    except Exception as exc:
        exit_code = 1
        result.update(failure=str(exc), error_type=type(exc).__name__, success=False)
        (out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        result["wall_seconds"] = time.monotonic() - start
        atomic(out / "sim_status.json", result)
        atomic(out / "result.json", result)
        print("RESULT", json.dumps(result), flush=True)
        if app:
            app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    sys.modules["simulation.run"] = sys.modules[__name__]
    raise SystemExit(main())
