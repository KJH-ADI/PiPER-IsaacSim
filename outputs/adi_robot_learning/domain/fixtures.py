"""Shared USD collider and photorealistic replay geometry (m)."""

from .cases import TARGET, THICK

FLOOR = "TrayFloor"
WALLS = ("TrayXm", "TrayXp", "TrayYm", "TrayYp")
REPLAY = {
    "Block": "Block",
    FLOOR: "Box/Bottom",
    "TrayXm": "Box/XM",
    "TrayXp": "Box/XP",
    "TrayYm": "Box/YM",
    "TrayYp": "Box/YP",
}


def parts(row):
    side, w, d, rim = map(float, row[:4])
    t = THICK
    x, y = TARGET.tolist()
    yield "Block", (side, side, side), None
    yield FLOOR, (w + 2 * t, d + 2 * t, t), (x, y, t / 2)
    for i, sign in enumerate([-1, 1]):
        yield (
            WALLS[i],
            (t, d + 2 * t, rim - t),
            (x + sign * (w + t) / 2, y, (rim + t) / 2),
        )
        yield WALLS[i + 2], (w, t, rim - t), (x, y + sign * (d + t) / 2, (rim + t) / 2)
