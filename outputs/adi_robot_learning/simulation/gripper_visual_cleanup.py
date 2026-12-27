"""Exclude two verified detached CAD triangles in this asset revision only."""

from pxr import Usd, UsdGeom, Gf


def apply_cleanup(stage):
    root = stage.GetPrimAtPath("/World/Piper/link8/visuals")
    for prim in list(Usd.PrimRange(root)):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    changes = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        # Fail closed for other asset revisions. Do not perform generic mesh trimming.
        if (
            len(points) != 5514
            or len(counts) != 1838
            or list(indices[:6]) != list(range(6))
        ):
            continue
        outliers = [i for i, p in enumerate(points) if p[0] > 0.04]
        if outliers != list(range(6)) or any(abs(p[0]) > 0.0281 for p in points[6:]):
            continue
        mesh.CreateHoleIndicesAttr([0, 1])
        kept = points[6:]
        mesh.CreateExtentAttr(
            [
                Gf.Vec3f(*(min(p[i] for p in kept) for i in range(3))),
                Gf.Vec3f(*(max(p[i] for p in kept) for i in range(3))),
            ]
        )
        changes.append(
            {
                "mesh": str(prim.GetPath()),
                "excluded_faces": [0, 1],
                "scope": "visual only; source asset and collision geometry unchanged",
            }
        )
    return changes
