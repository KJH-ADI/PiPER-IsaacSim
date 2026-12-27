"""Reproducible RGB-D challenge without loading the simulator."""

import unittest
import numpy as np
from domain.cases import rgb, PALETTE
from scripts.domain_optics import (
    plan,
    TYPES,
    classification,
    image_data,
    hex_srgb,
    aggregate,
    TABLE,
)


class OpticsTests(unittest.TestCase):
    def test_albedo_and_channel_range(self):
        self.assertEqual(
            [hex_srgb(rgb(j)) for j in range(8)], [v.lower() for _, v in PALETTE]
        )
        self.assertEqual(hex_srgb([0.0, 0.0, 1.0]), "#0000ff")
        self.assertEqual(hex_srgb([1.0, 0.0, 1.0]), "#ff00ff")
        self.assertEqual(len(hex_srgb(TABLE)), 7)

    def test_exposure_controlled_pairs(self):
        seen = set()
        known = {tuple(bytes.fromhex(v[1:])) for _, v in PALETTE}
        for seed in [311477, 715940]:
            batch = list(plan(seed, 64))
            self.assertEqual(batch, list(plan(seed, 64)))
            self.assertEqual(len(batch), 320)
            for i in range(64):
                block = batch[5 * i : 5 * i + 5]
                self.assertEqual([j["kind"] for j in block], list(TYPES))
                self.assertEqual(
                    [j["reference"] for j in block],
                    [2 * i, 2 * i + 1, 2 * i, 2 * i + 1, 2 * i],
                )
                for r in block:
                    self.assertTrue(0.3 <= r["gain"] <= 1.8)
                    self.assertEqual(r["gain"], block[0]["gain"])
                    self.assertEqual(r["novel"], block[0]["novel"])
                    self.assertEqual(r["tint"], block[0]["tint"])
                    self.assertTrue(all(0.62 - 1e-9 <= a <= 1 for a in r["tint"]))
                    self.assertEqual(len(set(r["novel"])), 2)
                    self.assertFalse(set(r["novel"]) & known)
                seen.update(block[0]["novel"])
        self.assertEqual(len(seen), 256)

    def test_color_only_compensation(self):
        ref = [[180, 50, 75], [90, 50, 75]]
        r = dict(
            table_rgb=[95, 186, 162], metadata=dict(cube_top_rgb=ref[1], rim_rgb=ref[1])
        )
        labels = classification(r, dict(cube=ref, tray=ref), np.array([190, 186, 162]))
        self.assertEqual(labels, [[1, 1], [0, 0]])
        self.assertEqual(r["metadata"]["rim_rgb"], [90, 50, 75])

    def test_depth_failure_kept_in_denominator(self):
        white = np.ones((800, 800, 3), dtype="u1") * 210
        r = image_data(np.zeros((800, 800), dtype="f4"), white)
        self.assertIsNone(r["measured"])
        self.assertTrue(r["error"])
        u = aggregate([dict(valid=0, identical=0, cube_true=None, gain=0.4)])
        self.assertEqual(u["images"], 1)
        self.assertEqual(u["valid"], 0)
        self.assertEqual(u["known"], 0)
        self.assertIsNone(u["cube_raw_correct"])
        self.assertIsNone(u["side_mm_mean"])


if __name__ == "__main__":
    unittest.main()
