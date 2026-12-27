"""Re-read the archived RTX observations and trace identities without launching Kit."""

import hashlib
import sys
import numpy as np
from PIL import Image
from scripts.place_study import digest
from records import get, put
from runner import folder_for, active
from domain.cases import evaluation_data
from domain.audit import require
from .measure import measure, scores, classify, prototypes, PARAMS


def audit(out):
    cfg = get(out / "config.json")
    r = get(out / "result.json")
    if cfg["action"] == "sense":
        expected = evaluation_data(cfg)
        require(
            r["camera"] == PARAMS and r["frames"] == len(expected), "camera metadata"
        )
        with np.load(out / "measurements.npz", allow_pickle=False) as f:
            require(np.array_equal(f["cases"], expected), "unexpected camera trial")
            observed = f["observations"]
        rows = []
        checked = []
        for i in range(len(observed)):
            color = np.array(Image.open(out / f"rgb_{i:03d}.png").convert("RGB"))
            with np.load(out / f"depth_{i:03d}.npz", allow_pickle=False) as f:
                depth = f["axial"]
            est, extra = measure(depth, color)
            require(np.array_equal(est, observed[i]), "depth reconstruction differs")
            rows.append(extra)
            checked.append(
                hashlib.sha256(color.tobytes() + depth.tobytes()).hexdigest()
            )
        require(len(set(checked)) == len(observed), "duplicate frame")
        require(rows == get(out / "observations.json"), "camera metadata changed")
        require(
            np.array_equal(expected[::2, :10], expected[1::2, :10]),
            "unmatched physical conditions",
        )
        require(
            (expected[::2, 10] == expected[::2, 11]).all()
            and (expected[1::2, 10] != expected[1::2, 11]).all(),
            "unmatched colors",
        )
        refs = get(out / "colors.json")
        if cfg["calibration"]:
            require(
                refs == get(folder_for(cfg["calibration"]) / "colors.json"),
                "RGB prototypes changed",
            )
        else:
            require(refs == prototypes(rows, expected), "RGB calibration changed")
        colors = classify(rows, refs)
        require(
            colors.tolist() == r["classes"]
            and scores(expected, observed) == r["errors"],
            "incorrect sensor metrics",
        )
        require(
            [r["cube_color_correct"], r["tray_color_correct"]]
            == (expected[:, 10:] == colors).sum(0).tolist(),
            "incorrect RGB totals",
        )
        return dict(
            verified=True,
            frames=len(checked),
            hashes=checked,
            measurements=digest(out / "measurements.npz"),
        )
    source = folder_for(cfg["source"])
    p = source / f"stage_{cfg['group']:03d}.npz"
    require(digest(p) == cfg["sha256"], "changed recording")
    frames = get(out / "frames.json")
    j = cfg["index"]
    require(r["frames"] == len(frames) == 85 and r["replay_only"], "invalid rendering")
    with np.load(p, allow_pickle=False) as f:
        t, loads = f["states"][:, j], f["force_n"][:, j]
        tick = int(f["abort_tick"][j])
        require(
            r["scene"] == f["cases"][j].tolist() and r["abort_tick"] == tick,
            "wrong case",
        )
    hashes = []
    for i, frame in enumerate(frames):
        k = 8 * i
        name = f"frame_{i:03d}.png"
        require(
            frame["sample"] == k
            and frame["filename"] == name
            and frame["states"] == t[k].tolist()
            and frame["force_n"] == loads[k].tolist()
            and frame["halted"] == (tick >= 0 and k >= tick),
            "wrong replay state",
        )
        with Image.open(out / name) as image:
            require(image.size == (1200, 800), "unexpected image size")
            image.verify()
        hashes.append(digest(out / name))
    require(
        len(set(hashes)) > 8 and (out / "episode.mp4").stat().st_size > 20000,
        "missing motion",
    )
    return dict(
        verified=True,
        frames=len(hashes),
        hashes=hashes,
        video=digest(out / "episode.mp4"),
        source=cfg["sha256"],
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        path = folder_for(key)
        info = audit(path)
        if active() == key and not (path / "audit.json").exists():
            put(path / "audit.json", info)
        else:
            require(info == get(path / "audit.json"), "audit digest differs")
        print(key, "OK", info["frames"], "frames")
