"""USD joint-frame FK for visual-only state mirroring (row-vector matrices)."""

import math
from pxr import Gf, UsdGeom, UsdPhysics


def frame(joint, index):
    p = joint.GetAttribute(f"physics:localPos{index}").Get() or Gf.Vec3f(0)
    q = joint.GetAttribute(f"physics:localRot{index}").Get() or Gf.Quatf(1)
    m = Gf.Matrix4d().SetRotate(Gf.Quatd(q))
    m.SetTranslateOnly(Gf.Vec3d(p))
    return m


def apply_recorded_pose(stage, states):
    """Place each link by USD joint frames using the 8 measured DOFs independently."""
    root = stage.GetPrimAtPath("/World/Piper/arm_base")
    poses = {str(root.GetPath()): UsdGeom.XformCache().GetLocalToWorldTransform(root)}
    pending = [
        p
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.Joint) and p.GetRelationship("physics:body0").GetTargets()
    ]
    while pending:
        progress = False
        for joint in tuple(pending):
            a, b = [
                str(joint.GetRelationship("physics:body" + side).GetTargets()[0])
                for side in ("0", "1")
            ]
            if a not in poses:
                continue
            motion = Gf.Matrix4d(1)
            axis = {
                "X": Gf.Vec3d(1, 0, 0),
                "Y": Gf.Vec3d(0, 1, 0),
                "Z": Gf.Vec3d(0, 0, 1),
            }.get(joint.GetAttribute("physics:axis").Get())
            if joint.IsA(UsdPhysics.RevoluteJoint) or joint.IsA(
                UsdPhysics.PrismaticJoint
            ):
                value = float(states[int(joint.GetName().removeprefix("joint")) - 1])
                if joint.IsA(UsdPhysics.RevoluteJoint):
                    motion.SetRotate(Gf.Rotation(axis, math.degrees(value)))
                else:
                    motion.SetTranslate(axis * value)
            poses[b] = (
                frame(joint, 1).GetInverse() * motion * frame(joint, 0) * poses[a]
            )
            pending.remove(joint)
            progress = True
        if not progress:
            raise ValueError("unresolved_joint_graph")
    for path, transform in poses.items():
        prim = stage.GetPrimAtPath(path)
        parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        if not prim.HasAttribute("xformOp:transform:recorded"):
            xf.AddTransformOp(opSuffix="recorded")
        attr = prim.GetAttribute("xformOp:transform:recorded")
        attr.Set(transform * parent.GetInverse())
        xf.SetXformOpOrder([UsdGeom.XformOp(attr)])
    return poses
