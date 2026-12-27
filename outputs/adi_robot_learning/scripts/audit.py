"""Recompute a saved probe's pass/fail from its trace without launching Kit or learning."""

import argparse
import hashlib
import numpy as np
from runner import folder_for
from records import get


def check(run_id):
    folder = folder_for(run_id)
    result = get(folder / "result.json")
    if result.get("task") == "domain":
        from domain.audit import audit as audit_domain

        return audit_domain(folder)
    episodes = get(folder / "episodes.json")
    if result.get("task") == "place":
        from .place_audit import audit

        return audit(folder, result, episodes)
    assert result["evaluation"] == "bilateral-lift-v2" and result["split"] == "probe"
    n = len(episodes)
    with np.load(folder / "replay.npz", allow_pickle=False) as f:
        t, force, y = f["states"], f["force_n"], f["offset_m"]
        assert t.shape == (193, n, 15) and force.shape == (9, n, 2)
        assert np.isfinite(t).all() and np.isfinite(force).all()
        assert np.array_equal(f["force_indices"], np.arange(144, 193, 6))
        assert f["hz"] == 120
        assert np.allclose(t[0, :, 9] + 0.13, y, atol=0.0001)
    z = t[144:, :, 10]
    gap = t[144:, :, 6] - t[144:, :, 7]
    hands = (force > 0.02).all(axis=2)
    passed = (z.min(axis=0) >= 0.070) & (np.ptp(z, axis=0) < 0.008)
    passed &= (gap > 0.029).all(axis=0) & (gap < 0.049).all(axis=0)
    passed &= (abs(t[-1, :, 8] - 0.30) < 0.035) & (abs(t[-1, :, 9] + 0.13 - y) < 0.035)
    passed &= (hands.sum(axis=0) >= 8) & hands[-1]
    dropped = (t[96:, :, 10].max(axis=0) >= 0.07) & (z[-1] < 0.055)
    assert passed.tolist() == [row["success"] for row in episodes]
    assert dropped.tolist() == [row["drop"] for row in episodes]
    assert passed.sum() == result["successes"] and n == result["episodes"]
    assert np.isclose(dropped.mean(), result["drop_rate"])
    paired = get(folder / "paired_trials.json", {})
    if paired:
        assert len(paired) == 9
        for label in ("probe", "wide", "stress"):
            positions = paired[label]["offset_m"]
            if label == "probe":
                assert np.allclose(positions, y)
            else:
                width = 0.022 if label == "wide" else 0.032
                assert np.allclose(positions, np.linspace(-width, width, n))
            for suffix in ("", "_masked_y", "_constant"):
                key = label + suffix
                assert paired[key]["offset_m"] == positions
                codes = paired[key]["codes"]
                summary = result if key == "probe" else result["diagnostics"][key]
                assert len(codes) == summary["episodes"] == n
                assert codes.count(0) == summary["successes"]
                assert np.isclose(codes.count(1) / n, summary["drop_rate"])
    elif "stress_constant" in result.get("diagnostics", {}):
        raise ValueError("missing paired comparisons")
    images = get(folder / "frames.json")
    assert get(folder / "render.json")["success"] and len(images) == 17
    hashes = set()
    for rec in images:
        i = round(rec["time_s"] * 120)
        assert np.allclose(rec["joints_rad"], t[i, 0, :6], atol=1e-5)
        raw = (folder / rec["filename"]).read_bytes()
        assert raw.startswith(b"\x89PNG")
        hashes.add(hashlib.sha256(raw).hexdigest())
    assert len(hashes) > 2
    print(
        f"{run_id} OK {passed.sum()}/{n} drop {dropped.sum()} frames {len(images)}, distinct PNG {len(hashes)}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("audit needs assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    for name in parser.parse_args().ids:
        check(name)
