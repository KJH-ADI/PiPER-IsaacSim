"""Standalone RTX rendering only, no physics or contact synthesis."""

import sys
import traceback
from records import get, put
from runner import folder_for, active


def sense(app, folder, cfg):
    import numpy as np
    from domain.cases import evaluation_data
    from .measure import PARAMS, measure, scores, prototypes, classify
    from .scene import Display
    from simulation.vision import save_png

    cam = Display(app, folder, perceive=True)
    rows = evaluation_data(cfg)
    values = []
    results = []
    for j, row in enumerate(rows):
        if (folder / "STOP").exists():
            return {"stopped": True}
        put(
            folder / "progress.json",
            dict(iteration=j, total=len(rows), phase="가상 RGB-D 촬영"),
        )
        cam.set_scene(row)
        color = cam.snap(10 if j == 0 else 5)
        depth = np.asarray(cam.depth.get_data()).squeeze().astype(np.float32)
        save_png(folder / f"rgb_{j:03d}.png", color)
        np.savez_compressed(folder / f"depth_{j:03d}.npz", axial=depth)
        estimate, extra = measure(depth, color)
        values.append(estimate)
        results.append(extra)
        print(
            "CAMERA",
            j,
            estimate.round(5).tolist(),
            extra["cube_top_rgb"],
            extra["rim_rgb"],
            flush=True,
        )
        if j == 0:
            save_png(folder / "preview.png", color)
    measured = np.stack(values)
    np.savez_compressed(folder / "measurements.npz", cases=rows, observations=measured)
    calibrate = not cfg["calibration"]
    refs = (
        prototypes(results, rows)
        if calibrate
        else get(folder_for(cfg["calibration"]) / "colors.json")
    )
    put(folder / "colors.json", refs)
    put(folder / "observations.json", results)
    labels = classify(results, refs)
    correct = (labels == rows[:, 10:12]).sum(0).tolist()
    put(
        folder / "progress.json",
        dict(iteration=len(rows), total=len(rows), phase="센서 기록 대조"),
    )
    return dict(
        task="domain_media",
        camera=PARAMS,
        calibration=calibrate,
        frames=len(rows),
        cube_color_correct=correct[0],
        tray_color_correct=correct[1],
        errors=scores(rows, measured),
        classes=labels.tolist(),
        synthetic=True,
    )


def movie(app, folder, cfg):
    import numpy as np
    from domain.criteria import CODES, ABORT
    from .scene import Display, matrix
    from simulation.mirror_kinematics import apply_recorded_pose
    from simulation.vision import save_png
    from simulation.sim_ik import IK
    from simulation.replay import encode
    from scripts.place_study import digest

    source = folder_for(cfg["source"])
    job = get(source / "result.json")["groups"][cfg["group"]]
    record = source / ("stage_%03d.npz" % cfg["group"])
    if record.is_symlink() or digest(record) != cfg["sha256"]:
        raise ValueError("record changed")
    j = cfg["index"]
    with np.load(record, allow_pickle=False) as data:
        row = data["cases"][j]
        trace = data["states"][:, j]
        force = data["force_n"][:, j]
        tick = int(data["abort_tick"][j])
        reason = ABORT[int(data["abort"][j])]
        result = CODES[int(data["code"][j])]
    if trace.shape != (673, 15) or not np.isfinite(trace).all():
        raise ValueError("invalid trace")
    cam = Display(app, folder)
    cam.set_scene(row)
    check = IK(cam.stage)
    frames = []
    for number, k in enumerate(range(0, 673, 8)):
        if (folder / "STOP").exists():
            return {"stopped": True}
        st = trace[k]
        transforms = apply_recorded_pose(cam.stage, st[:8])
        if not np.allclose(
            np.array(transforms["/World/Piper/link6"]).T, check.fk(st[:6]), atol=1e-5
        ):
            raise RuntimeError("invalid joint projection")
        cam.ops["Block"].Set(matrix([row[0]] * 3, st[8:11], st[11:]))
        color = cam.snap(8 if k == 0 else 4)
        filename = f"frame_{number:03d}.png"
        save_png(folder / filename, color)
        if k in (0, 240, 384, 672):
            save_png(folder / "preview.png", color)
        frames.append(
            dict(
                filename=filename,
                sample=k,
                time_s=k / 120,
                states=st.tolist(),
                force_n=force[k].tolist(),
                halted=tick >= 0 and k >= tick,
            )
        )
        put(
            folder / "progress.json",
            dict(phase="물리 기록을 영상으로 재생", iteration=len(frames), total=85),
        )
    put(folder / "frames.json", frames)
    encode(folder)
    return dict(
        task="domain_media",
        method=job["method"],
        guard=job["guard"],
        fault=job["fault"],
        source=cfg["source"],
        group=cfg["group"],
        index=j,
        frames=len(frames),
        abort=reason,
        abort_tick=tick,
        outcome=result,
        scene=row.tolist(),
        video="episode.mp4",
        replay_only=True,
    )


def main():
    key = sys.argv[1]
    out = folder_for(key)
    if (
        active() != key
        or get(out / "state.json").get("mode") != "domain_media"
        or (out / "result.json").exists()
    ):
        raise RuntimeError("fresh supervised job required")
    from simulation.run import launch

    app = launch()
    try:
        cfg = get(out / "config.json")
        result = {"sense": sense, "movie": movie}[cfg["action"]](app, out, cfg)
        put(out / "result.json", result)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
