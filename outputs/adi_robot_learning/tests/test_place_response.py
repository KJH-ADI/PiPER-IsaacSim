import unittest

import numpy as np

from scripts.place_response import grid, describe, STEP


class TestResponse(unittest.TestCase):
    def test_perfect_tracking(self):
        g = grid()
        self.assertEqual(g.shape, (17, 19, 17, 3))
        for row in describe(g, g):
            self.assertEqual(row["mae"], 0)
            self.assertEqual(row["mean_delta"], STEP)
            self.assertEqual(row["reversed_pct"], 0)
            self.assertEqual(row["n"], 5491)
            for axis in ("x_mm", "y_mm", "yaw_deg"):
                self.assertEqual(
                    row["mean_abs_delta_" + axis], STEP if axis == row["axis"] else 0
                )

    def test_unresponsive_reversed_and_crossed(self):
        g = grid()
        y = np.zeros_like(g)
        y[..., 1] = g[..., 0]
        y[..., 2] = -g[..., 2]
        x, cross, angle = describe(g, y)
        self.assertEqual(x["mean_gain"], 0)
        self.assertEqual(cross["mean_gain"], 0)
        self.assertEqual(x["mean_abs_delta_y_mm"], STEP)
        self.assertEqual(angle["mean_gain"], -1)
        self.assertEqual(angle["reversed_pct"], 100)
        y[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(describe(g, y))
