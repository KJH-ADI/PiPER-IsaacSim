"""Statistics and local reader contracts, independent of experimental scores."""

import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scripts.domain_report import with_pairs, wilson, written, original
from domain import cases


class TestEstimates(unittest.TestCase):
    def test_matched_scene_reference(self):
        b = np.array([1, 1, 0, 0], dtype=bool)
        p = np.array([[1, 0, 0, 0], [1, 1, 0, 1]], dtype=bool)
        diff = with_pairs(p, b)
        self.assertEqual(diff, with_pairs(p, b))
        self.assertEqual(diff["difference_pp"], 0.0)
        self.assertEqual(diff["base_scenes"], 4)
        self.assertEqual(diff["paired_trials"], 8)
        self.assertEqual(diff["a_more"], 1)
        self.assertEqual(diff["b_more"], 1)
        self.assertEqual(diff["both_success"], 3)
        self.assertEqual(diff["both_failed"], 3)
        self.assertLess(diff["low_pp"], 0)
        self.assertGreater(diff["high_pp"], 0)
        self.assertEqual(diff["per_seed_min_pp"], -25.0)
        self.assertEqual(diff["per_seed_max_pp"], 25.0)
        self.assertEqual(with_pairs(p, p)["high_pp"], 0)
        self.assertEqual(with_pairs(p, p)["low_pp"], 0)
        self.assertGreater(wilson(0, 1024)[1], 0)
        self.assertLess(wilson(1024, 1024)[0], 1)
        self.assertAlmostEqual(wilson(1024, 1024)[0], 0.9962625959, places=5)

    def test_keep_twins_together(self):
        a = np.tile([1, 0], 10)
        b = 1 - a
        cluster = with_pairs(a, b, 2)
        self.assertEqual(cluster["low_pp"], 0)
        self.assertEqual(cluster["high_pp"], 0)
        self.assertEqual(cluster["base_scenes"], 10)
        self.assertGreater(with_pairs(a, b, 1)["high_pp"], 0)
        with self.assertRaises(ValueError):
            with_pairs(a, b, 3)

    def test_case_roundtrip(self):
        row = cases.dataset(64, "pilot", 981, 1)[0]
        human = original(row)
        self.assertAlmostEqual(human["side_mm"], float(row[0]) * 1000)
        self.assertAlmostEqual(human["x_mm"], 300 + float(row[4]) * 1000)
        self.assertAlmostEqual(human["y_mm"], -130 + float(row[5]) * 1000)
        self.assertAlmostEqual(human["mass_g"], float(row[7]) * 1000)
        with TemporaryDirectory() as directory:
            written(Path(directory), "scenes", [human])
            with (Path(directory) / "domain_scenes.csv").open(
                encoding="utf-8-sig"
            ) as stream:
                view = list(csv.DictReader(stream))[0]
            self.assertEqual(view["tray_name"], cases.PALETTE[int(row[-1])][0])
            self.assertAlmostEqual(float(view["mu_s"]), row[8])


class TestSupplement(unittest.TestCase):
    def test_only_paired_xy_changes(self):
        from scripts.domain_bias import observations

        with TemporaryDirectory() as tmp:
            cfg = dict(seed=813039, profile="standard", envs=128, split="vision")
            truth = cases.evaluation_data(cfg)
            initial = truth[:, :7].copy()
            initial[:, 0] += 0.00015
            np.savez_compressed(
                Path(tmp) / "measurements.npz", cases=truth, observations=initial
            )
            before = observations(Path(tmp), cfg["seed"], 0)
            small = observations(Path(tmp), cfg["seed"], 10)
            large = observations(Path(tmp), cfg["seed"], 25)
            np.testing.assert_equal(before["observations"], initial)
            np.testing.assert_equal(small["cases"], large["cases"])
            np.testing.assert_equal(
                small["observations"][:, [0, 1, 2, 3, 6]], initial[:, [0, 1, 2, 3, 6]]
            )
            np.testing.assert_allclose(small["bias_m"][::2], small["bias_m"][1::2])
            np.testing.assert_allclose(large["bias_m"], 2.5 * small["bias_m"])
            np.testing.assert_allclose(np.linalg.norm(large["bias_m"], axis=1), 0.025)

    def test_release_timing(self):
        from scripts.domain_breakdown import analyze, describe

        n = 4
        x = cases.dataset(n, "probe", 1200, 0)
        t = np.zeros((673, n, 15), dtype="f4")
        f = np.zeros((673, n, 5), dtype="f4")
        t[460:, :, 6] = x[:, 0] + 0.009
        f[480:486, 0, 1] = 0.17
        t[480, 1, 6] = x[1, 0] + 0.002
        f[395, 2, 3] = 0.5
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage_000.npz"
            np.savez_compressed(
                path,
                states=t,
                force_n=f,
                cases=x,
                code=[8, 8, 4, 0],
                abort_tick=[-1] * n,
                stable=[True] * n,
                actions=np.zeros((n, 9)),
                detached=[False, False, True, True],
                success=[False] * 3 + [True],
                collision=[False, False, True, False],
                landing_error_mm=np.zeros(n),
            )
            rows = list(
                analyze(
                    path,
                    dict(study="primary", seed=1200),
                    dict(method="geometry", seed=None),
                    0,
                    "unit",
                )
            )
            self.assertEqual(rows[0]["first_free_to_end_tick"], 486)
            self.assertEqual(rows[1]["first_free_to_end_tick"], 481)
            self.assertEqual(rows[2]["contact"], "tray")
            self.assertEqual(rows[2]["phase"], "lower")
            self.assertEqual(rows[3]["first_collision_tick"], None)
            stats = describe(rows)
            self.assertEqual(stats["not_open_force_only"], 1)
            self.assertEqual(stats["not_open_gap_only"], 1)
            self.assertEqual(stats["rejected_despite_rest"], 3)
