"""Render recorded validation states without invoking a policy or integrating a new episode."""

from pathlib import Path
import sys
import time
import traceback

from .run import ROOT, DEFAULT, atomic, launch


def render(app, out, info):
    import numpy as np
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics
    from .mirror_kinematics import apply_recorded_pose
    from .scene import build
    from .sim_ik import IK
    from .vision import View

    import json

    config_path = out / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    source = out
    if config.get("mode") == "render":
        from runner import folder_for

        source = folder_for(config["source"])
    with np.load(source / "replay.npz", allow_pickle=False) as recorded:
        place = "task" in recorded and str(recorded["task"]) == "place"
        states = recorded["states"]
        hz = float(recorded["hz"])
    if (
        states.ndim != 3
        or states.shape[2] != 15
        or states.shape[1] < 1
        or not 2 <= len(states) <= 2000
        or hz != 120
    ):
        raise ValueError(
            "expects 120 Hz [frame,env,15] with recorded block quaternion xyzw"
        )
    index = config.get("replay_index", 0) if place else 0
    if not 0 <= index < states.shape[1]:
        raise ValueError("invalid replay index")
    trace = states[:, index]
    if not np.isfinite(trace).all() or not np.allclose(
        np.linalg.norm(trace[:, 11:], axis=1), 1, atol=1e-3
    ):
        raise ValueError("invalid state or block orientation")

    scene, _ = build(out, DEFAULT)
    omni.usd.get_context().open_stage(str(scene))
    for _ in range(20):
        app.update()
    stage = omni.usd.get_context().get_stage()
    # Only the new placement task contains a physical tray.
    for name in [
        "Box",
        "Plate",
        "Clamp0",
        "Clamp1",
        "MarkX0",
        "MarkX1",
        "MarkY0",
        "MarkY1",
    ]:
        if name == "Box" and place:
            continue
        prim = stage.GetPrimAtPath(f"/World/{name}")
        prim.SetActive(False)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    block = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Block"))
    block.ClearXformOpOrder()
    block_xf = block.AddTransformOp(opSuffix="recorded")
    view = View(stage, out, IK(stage))
    if place:
        indices = np.arange(0, len(trace), 8)
        info["task"] = "place"
        info["episode"] = json.loads((source / "episodes.json").read_text())[index]
    else:
        indices = np.linspace(0, len(trace) - 1, min(17, len(trace)), dtype=int)
    info.update(
        env_index=index,
        hz=hz,
        samples=len(trace),
        frames=0,
        interpolated=False,
        quaternion_order="xyzw",
    )
    for i in indices:
        if (out / "STOP").exists():
            info["stopped"] = True
            raise RuntimeError("stopped")
        row = trace[i]
        # Recorded state, not a second rollout. No world.step, no inferred block orientation.
        poses = apply_recorded_pose(stage, row[:8])
        mat = Gf.Matrix4d(1.0).SetRotate(
            Gf.Quatd(float(row[14]), Gf.Vec3d(*map(float, row[11:14])))
        )
        mat.SetTranslateOnly(Gf.Vec3d(*map(float, row[8:11])))
        block_xf.Set(Gf.Matrix4d(1.0).SetScale(0.04) * mat)
        if not np.allclose(
            np.array(poses["/World/Piper/link6"]).T, view.ik.fk(row[:6]), atol=1e-5
        ):
            raise RuntimeError("replay_kinematic_mismatch")
        phase = "recorded"
        if place:
            from evaluation.placement import PHASES, TICKS

            phase = PHASES[min(len(PHASES) - 1, int(i) // TICKS)]
        view.capture(None, row[:6], phase)
        view.frames[-1].update(
            time_s=float(i / hz),
            sample=int(i),
            cube_position_m=row[8:11].tolist(),
            gap_mm=float((row[6] - row[7]) * 1000),
            cube_xyzw=row[11:].tolist(),
        )
        info["frames"] = len(view.frames)
        atomic(out / "frames.json", view.frames)
        atomic(out / "render.json", info)
        print("REPLAY", int(i), info["frames"], flush=True)
    if place:
        encode(out)
        info["video"] = "episode.mp4"
        if config.get("mode") == "render":
            atomic(
                out / "result.json",
                dict(
                    task="place",
                    source=source.name,
                    episode=info["episode"],
                    replay_index=index,
                    duration_s=(len(trace) - 1) / hz,
                    video="episode.mp4",
                    replay_only=True,
                ),
            )


def encode(out):
    """Encode rendered 15 fps observations with the existing local ffmpeg binary."""
    import subprocess
    import imageio_ffmpeg

    binaries = Path(imageio_ffmpeg.__file__).parent / "binaries"
    ffmpeg = next(binaries.glob("ffmpeg-linux-x86_64-*"))
    subprocess.run(
        [
            str(ffmpeg),
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            "15",
            "-i",
            str(out / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(out / "episode.mp4"),
        ],
        check=True,
        timeout=60,
    )


def main():
    out = Path(sys.argv[1]).resolve(strict=True)
    if (
        not out.is_relative_to(ROOT)
        or out == ROOT
        or (out / "scene.usda").exists()
        or (out / "render.json").exists()
        or (out / "preview.png").exists()
    ):
        raise SystemExit("Choose a fresh local render directory containing replay.npz.")
    start = time.monotonic()
    app = None
    info = dict(success=False, failure=None, source="recorded_states", phase="startup")
    try:
        atomic(out / "render.json", info)
        if (out / "STOP").exists():
            raise RuntimeError("stopped")
        app = launch()
        info.update(phase="render")
        render(app, out, info)
        info.update(success=True, phase="complete")
    except Exception as exc:
        info.update(failure=str(exc), phase="failed")
        (out / "render_error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        info.update(wall_seconds=time.monotonic() - start)
        atomic(out / "render.json", info)
        if app:
            app.close(exit_code=0 if info["success"] else 1)
    return 0 if info["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
