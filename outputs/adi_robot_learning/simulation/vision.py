"""Synthetic overhead RGB plus wrist RGB and axial depth, in metres."""

import json
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation

from .camera_intrinsics import apply_intrinsics


def save_png(path, rgb):
    tmp = path.with_suffix(".part")
    Image.fromarray(rgb).save(tmp, format="PNG", compress_level=2)
    tmp.replace(path)


def attach(product, name):
    annotator = rep.AnnotatorRegistry.get_annotator(name)
    annotator.attach([product])
    return annotator


class View:
    def __init__(self, stage, folder, ik):
        self.folder = folder
        self.ik = ik
        self.frames = []
        self.profile = json.loads(Path(__file__).with_name("wrist.json").read_text())
        calibration = self.profile["extrinsic"]
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_quat(calibration["orientation"]).as_matrix()
        mount[:3, 3] = calibration["position"]
        fix = np.eye(4)
        fix[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
        self.offset = fix @ mount
        camera = UsdGeom.Camera.Define(stage, "/World/ActiveWrist")
        apply_intrinsics(camera, self.profile["intrinsics"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 2))
        self.op = camera.AddTransformOp()
        self.wrist = rep.create.render_product(str(camera.GetPath()), (640, 480))
        self.overview = rep.create.render_product("/World/Overview", (960, 640))
        self.color = attach(self.wrist, "rgb")
        self.depth = attach(self.wrist, "distance_to_image_plane")
        self.overhead = attach(self.overview, "rgb")

    def capture(self, world, joints, phase):
        # Hold the physical state fixed until both render products have caught up.
        transform = self.ik.fk(joints) @ self.offset
        camera_world = transform @ np.diag([1, -1, -1, 1])
        self.op.Set(Gf.Matrix4d(camera_world.T.tolist()))
        if world is None:
            rep.orchestrator.step(delta_time=0.0, pause_timeline=True, rt_subframes=5)
        else:
            rep.orchestrator.step(delta_time=0.0, pause_timeline=False)
            for _ in range(25 if not self.frames else 6):
                world.render()
        overview = np.asarray(self.overhead.get_data())
        wrist = np.asarray(self.color.get_data())
        depth = np.asarray(self.depth.get_data()).squeeze().astype(np.float32)
        print(
            "CAMERA",
            overview.shape,
            wrist.shape,
            depth.shape,
            overview.std(),
            wrist.std(),
            flush=True,
        )
        if (
            overview.shape[:2] != (640, 960)
            or wrist.shape[:2] != (480, 640)
            or depth.shape != (480, 640)
            or overview[..., :3].std() < 1
            or wrist[..., :3].std() < 1
        ):
            raise RuntimeError("camera_missing_or_blank")
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            raise RuntimeError("depth_invalid")
        # Fixed grayscale, near is light. Invalid values and >= 0.6 m are black.
        vis = np.zeros(depth.shape, np.uint8)
        vis[valid] = np.clip(255 * (1 - depth[valid] / 0.6), 0, 255)
        index = len(self.frames)
        out = self.folder
        filename = f"frame_{index:03d}.png"
        save_png(out / filename, overview[..., :3])
        save_png(out / "preview.png", overview[..., :3])
        save_png(out / "wrist.png", wrist[..., :3])
        save_png(out / "depth.png", vis)
        (out / "sensors").mkdir(exist_ok=True)
        save_png(out / "sensors" / f"wrist_{index:03d}.png", wrist[..., :3])
        np.savez_compressed(out / "sensors" / f"depth_{index:03d}.npz", depth_m=depth)
        self.frames.append(
            dict(
                filename=filename,
                phase=phase,
                time_s=float(world.current_time) if world else None,
                depth_fraction=float(valid.mean()),
                joints_rad=joints.tolist(),
                camera_to_world=transform.tolist(),
            )
        )
