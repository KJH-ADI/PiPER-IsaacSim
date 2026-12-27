"""Build an experiment-specific USD layer, using the local PiPER reference read-only."""

from pathlib import Path

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from .gripper_visual_cleanup import apply_cleanup

ASSET = Path("/opt/lab-assets/piper/8e1f88f/USD/piper_v1.usd")
INNER = (0.16, 0.12, 0.07)
WALL = 0.008
RIM = WALL + INNER[2]


def box(stage, name, xyz, size, color, collision=True):
    shape = UsdGeom.Cube.Define(stage, f"/World/{name}")
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddScaleOp().Set(Gf.Vec3d(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def build(folder, cfg):
    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(cfg["light"])
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(cfg["light"] * 0.55)
    key.CreateAngleAttr(3)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-18, 35, 45))

    # A provisional tabletop with a flush base plate. Markings have no collider.
    box(stage, "Table", [0.25, 0, -0.02], [1.0, 0.8, 0.04], [0.38, 0.26, 0.16])
    box(
        stage, "Plate", [0, 0, -0.003], [0.185, 0.19, 0.0061], [0.15, 0.17, 0.19], False
    )
    for i, sign in enumerate((-1, 1)):
        box(
            stage,
            f"Clamp{i}",
            [-0.055, 0.103 * sign, 0.012],
            [0.032, 0.021, 0.024],
            [0.16, 0.18, 0.21],
        )
        box(
            stage,
            f"MarkX{i}",
            [0.325, -0.15 + sign * 0.119, 0.0001],
            [0.25, 0.003, 0.0001],
            [0.88, 0.68, 0.22],
            False,
        )
        box(
            stage,
            f"MarkY{i}",
            [0.325 + sign * 0.125, -0.15, 0.0001],
            [0.003, 0.24, 0.0001],
            [0.88, 0.68, 0.22],
            False,
        )

    robot = stage.DefinePrim("/World/Piper", "Xform")
    robot.GetReferences().AddReference(str(ASSET), "/World/piper_camera")
    if not stage.GetPrimAtPath("/World/Piper/link6"):
        raise RuntimeError("Missing PiPER USD or unexpected prim layout")
    visual = apply_cleanup(stage)
    limits = []
    for i in range(1, 9):
        joint = stage.GetPrimAtPath(f"/World/Piper/joints/joint{i}")
        drv = UsdPhysics.DriveAPI.Get(joint, "angular" if i <= 6 else "linear")
        drv.CreateStiffnessAttr(3000 if i <= 6 else 800)
        drv.CreateDampingAttr(150 if i <= 6 else 30)
        drv.CreateMaxForceAttr(100 if i <= 6 else 15)
        if i > 6:
            drv.CreateTargetPositionAttr((1 if i == 7 else -1) * cfg["width"] / 2)
        limits.append(
            dict(
                name=f"joint{i}",
                unit="deg" if i <= 6 else "m",
                axis=str(joint.GetAttribute("physics:axis").Get()),
                lower=joint.GetAttribute("physics:lowerLimit").Get(),
                upper=joint.GetAttribute("physics:upperLimit").Get(),
            )
        )

    side = cfg["size"]
    block = box(
        stage,
        "Block",
        [cfg["cube_x"], cfg["cube_y"], side / 2 + 0.002],
        [side] * 3,
        [1.0, 0.19, 0.018],
    )
    rotation = block.AddRotateZOp()
    rotation.Set(cfg["yaw"])
    ops = block.GetOrderedXformOps()
    block.SetXformOpOrder([ops[0], rotation, ops[1]])
    UsdPhysics.RigidBodyAPI.Apply(block.GetPrim())
    UsdPhysics.MassAPI.Apply(block.GetPrim()).CreateMassAttr(cfg["mass"])

    x, y = cfg["tray_x"], cfg["tray_y"]
    w, d, h = INNER
    t = WALL
    UsdGeom.Xform.Define(stage, "/World/Box")
    blue = [0.024, 0.17, 0.25]
    box(
        stage,
        "Box/Bottom",
        [x, y, t / 2],
        [w + 2 * t, d + 2 * t, t],
        [0.055, 0.26, 0.33],
    )
    for sign, tag in [(-1, "M"), (1, "P")]:
        box(
            stage,
            "Box/X" + tag,
            [x + sign * (w + t) / 2, y, t + h / 2],
            [t, d + 2 * t, h],
            blue,
        )
        box(
            stage,
            "Box/Y" + tag,
            [x, y + sign * (d + t) / 2, t + h / 2],
            [w, t, h],
            blue,
        )

    mat = UsdShade.Material.Define(stage, "/World/ContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(cfg["friction"])
    physics.CreateDynamicFrictionAttr(cfg["friction"] * 0.89)
    physics.CreateRestitutionAttr(0.0)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
    for path in ["/World/Piper/arm_base", "/World/Block"]:
        prim = stage.GetPrimAtPath(path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateSolverPositionIterationCountAttr(16)
            api.CreateSolverVelocityIterationCountAttr(4)

    overview = UsdGeom.Camera.Define(stage, "/World/Overview")
    view = (
        Gf.Matrix4d()
        .SetLookAt(
            Gf.Vec3d(0.77, -0.78, 0.75), Gf.Vec3d(0.19, 0, 0.17), Gf.Vec3d(0, 0, 1)
        )
        .GetInverse()
    )
    overview.AddTransformOp().Set(view)
    overview.CreateFocalLengthAttr(21.0)
    overview.CreateHorizontalApertureAttr(20.955)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
    path = folder / "scene.usda"
    stage.GetRootLayer().Export(str(path))
    return path, dict(
        asset=str(ASSET),
        joints=limits,
        visual_cleanup=visual,
        tray_inner_m=list(INNER),
        tray_wall_m=WALL,
        table_size_m=[1.0, 0.8, 0.04],
        simulated_only=True,
        configuration=cfg,
    )
