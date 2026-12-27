"""Match an ideal/rectified pinhole camera using OpenUSD film dimensions."""

import math


def film_values(k):
    if not all(
        math.isfinite(float(k[n])) for n in ["width", "height", "fx", "fy", "cx", "cy"]
    ):
        raise ValueError("Nonfinite intrinsics")
    if min(k["width"], k["height"], k["fx"], k["fy"]) <= 0:
        raise ValueError("Invalid intrinsics")
    focal = 18.0
    return {
        "focal": focal,
        "horizontal": k["width"] * focal / k["fx"],
        "vertical": k["height"] * focal / k["fy"],
        "offset_x": (k["width"] / 2 - k["cx"]) * focal / k["fx"],
        "offset_y": (k["cy"] - k["height"] / 2) * focal / k["fy"],
    }


def apply_intrinsics(camera, k):
    v = film_values(k)
    camera.GetFocalLengthAttr().Set(v["focal"])
    camera.GetHorizontalApertureAttr().Set(v["horizontal"])
    camera.GetVerticalApertureAttr().Set(v["vertical"])
    camera.GetHorizontalApertureOffsetAttr().Set(v["offset_x"])
    camera.GetVerticalApertureOffsetAttr().Set(v["offset_y"])
