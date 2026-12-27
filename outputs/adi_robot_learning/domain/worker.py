"""Headless, simulation-only entrypoint. Never launch this module directly."""

import sys
import traceback
from records import ROOT, get, put
from runner import folder_for, active


def main():
    key = sys.argv[1]
    sys.argv = sys.argv[:1]
    folder = folder_for(key)
    s = get(folder / "state.json")
    if (
        active() != key
        or s["mode"] != "domain"
        or s["status"] != "running"
        or (folder / "result.json").exists()
    ):
        raise SystemExit("requires fresh supervised simulation")
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        kit_args=f"--portable-root {ROOT}/.runtime/kit-lab --/app/enableTelemetry=false --/telemetry/enableAnonymousData=false --/isaac/startup/ros_bridge_extension=",
    ).app
    env = None
    try:
        from .env import VariablePlace
        from .cases import evaluation_data, training_data

        c = get(folder / "config.json")
        if c["action"] in ("train", "resume"):
            data = training_data(c["envs"], c["seed"], 0, c["profile"], c["variant"])
            from .train import run
        else:
            data = evaluation_data(c)
            from .evaluate import run
        env = VariablePlace(folder, data, c["seed"])
        result = run(env, folder, c)
        put(folder / "result.json", result)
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
