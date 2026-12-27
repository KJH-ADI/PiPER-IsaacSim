"""Kit-only worker. CLI and browser launch this via adi.py."""

import sys, traceback
from pathlib import Path
from records import ROOT, put, get


def main():
    folder = Path(sys.argv[1]).resolve()
    sys.argv = sys.argv[:1]
    cfg = get(folder / "config.json")
    put(
        folder / "progress.json",
        {"phase": "Isaac Lab 준비", "iteration": 0, "total": cfg["iterations"]},
    )
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        kit_args=f"--portable-root {ROOT}/.runtime/kit-lab --/app/enableTelemetry=false --/telemetry/enableAnonymousData=false --/isaac/startup/ros_bridge_extension=",
    )
    app = launcher.app
    env = None
    try:
        if cfg.get("task") == "place":
            from .placement_env import PiperPlace as Environment

            if cfg["mode"] == "probe":
                from .place_probe import execute
            else:
                from .place_loop import execute
        else:
            from .lift import PiperLift as Environment
            from .loop import execute
        env = Environment(folder, cfg["envs"], cfg["seed"])
        if cfg.get("task") == "place":
            env.version = "piper-place-v" + str(cfg.get("place_version", 1))
        result = execute(env, cfg, folder)
        put(folder / "result.json", result)
        print("RESULT", result, flush=True)
    except Exception:
        (folder / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
