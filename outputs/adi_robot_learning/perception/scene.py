"""Build display-only USD from the same lane definitions used by the physics code."""

from pxr import UsdGeom, UsdPhysics, Gf
import numpy as np
import omni.usd
import omni.replicator.core as rep
from domain.fixtures import parts, REPLAY
from domain.cases import rgb
from simulation.run import DEFAULT
from simulation.scene import build
from simulation.vision import attach
from .measure import RES, FOCAL, HEIGHT, X0, Y0


def matrix(size, center, q=None):
    m = Gf.Matrix4d(1.0)
    if q is not None:
        m.SetRotate(Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))
    m.SetTranslateOnly(Gf.Vec3d(*map(float, center)))
    return Gf.Matrix4d(1.0).SetScale(Gf.Vec3d(*map(float, size))) * m


class Display:
    def __init__(self, app, folder, *, perceive=False):
        path, _ = build(folder, DEFAULT)
        omni.usd.get_context().open_stage(str(path))
        for _ in range(22):
            app.update()
        self.stage = stage = omni.usd.get_context().get_stage()
        for name in (
            "Plate",
            "Clamp0",
            "Clamp1",
            "MarkX0",
            "MarkX1",
            "MarkY0",
            "MarkY1",
        ):
            stage.GetPrimAtPath("/World/" + name).SetActive(False)
        if perceive:
            stage.GetPrimAtPath("/World/Piper").SetActive(False)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        self.ops = {}
        self.colors = {}
        for name, sub in REPLAY.items():
            shape = UsdGeom.Cube.Get(stage, "/World/" + sub)
            if not shape or shape.GetSizeAttr().Get() != 1:
                raise RuntimeError("unexpected display geometry")
            shape.ClearXformOpOrder()
            self.ops[name] = shape.AddTransformOp(opSuffix="scene")
            self.colors[name] = shape.GetDisplayColorAttr()
        if perceive:
            camera = UsdGeom.Camera.Define(stage, "/World/Inspection")
            camera.AddTranslateOp().Set(Gf.Vec3d(X0, Y0, HEIGHT))
            camera.CreateFocalLengthAttr(FOCAL * 20 / RES)
            camera.CreateHorizontalApertureAttr(20.0)
            camera.CreateVerticalApertureAttr(20.0)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 2.0))
            self.product = rep.create.render_product(str(camera.GetPath()), (RES, RES))
            self.color = attach(self.product, "rgb")
            self.depth = attach(self.product, "distance_to_image_plane")
        else:
            self.product = rep.create.render_product("/World/Overview", (1200, 800))
            self.color = attach(self.product, "rgb")
        for _ in range(12):
            app.update()

    def set_scene(self, row):
        for key, dims, center in parts(row):
            self.colors[key].Set([Gf.Vec3f(*rgb(row[10 if key == "Block" else 11]))])
            if center is not None:
                self.ops[key].Set(matrix(dims, center))
            else:
                initial = (0.30 + row[4], -0.13 + row[5], row[0] / 2 + 0.001)
                yaw = float(row[6]) * 0.5
                self.ops[key].Set(
                    matrix(dims, initial, [0, 0, np.sin(yaw), np.cos(yaw)])
                )

    def snap(self, subframes):
        rep.orchestrator.step(
            delta_time=0.0, pause_timeline=True, rt_subframes=subframes
        )
        color = np.asarray(self.color.get_data())[..., :3].copy()
        if color.ndim != 3 or color.std() < 1 or color.dtype != np.uint8:
            raise RuntimeError("invalid camera color data")
        return color
