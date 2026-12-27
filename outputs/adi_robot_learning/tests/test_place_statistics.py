import unittest

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Run with the Kit Python wrapper")
class Statistics(unittest.TestCase):
    def test_perfect_score_still_has_uncertainty(self):
        from scripts.place_statistics import wilson

        low, high = wilson(384, 384)
        self.assertEqual(high, 1)
        self.assertTrue(0.98 < low < 1)
        symmetric = wilson(0, 384)
        self.assertAlmostEqual(symmetric[1], 1 - low)
        with self.assertRaises(ValueError):
            wilson(0, 0)
        with self.assertRaises(ValueError):
            wilson(2, 1)

    def test_paired_effect_and_resampling(self):
        from scripts.place_statistics import effect, stats

        a = [[1, 0, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]]
        b = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1]]
        same = effect(a, a, draws=500)
        self.assertEqual((same["low_pp"], same["high_pp"]), (0, 0))
        x = effect(a, b, draws=500)
        y = effect(b, a, draws=500)
        self.assertEqual(x["by_seed_pp"], [25, 25, 0])
        self.assertEqual(x["wins"], [1, 2, 0])
        self.assertEqual(x["losses"], [0, 1, 0])
        self.assertAlmostEqual(x["low_pp"], -y["high_pp"])
        self.assertAlmostEqual(x["high_pp"], -y["low_pp"])
        self.assertEqual(stats(a)["all_models_pass"], 1)
        self.assertEqual(stats(a)["no_model_pass"], 0)
        with self.assertRaises(ValueError):
            effect(a, b[:2])
        with self.assertRaises(ValueError):
            stats([[0, 2]])

    def test_bins_cover_once(self):
        from scripts.place_statistics import pose_bins

        x = np.array([[-0.04, -0.045, 0.0], [0.0, 0.0, 0.5], [0.04, 0.045, 0.7]])
        for name in ("angle_deg", "dx_mm", "dy_mm"):
            bins = [v for (axis, lo, hi), v in pose_bins(x).items() if axis == name]
            self.assertEqual(np.sum(bins, axis=0).tolist(), [1, 1, 1])

    def test_release_time(self):
        from scripts.place_statistics import physical

        t = np.zeros((673, 2, 15))
        t[:, :, 14] = 1
        t[:, :, 10] = 0.035
        v = np.zeros((673, 2, 6))
        f = np.zeros((673, 2, 5))
        f[430:441, 1, :2] = 0.03
        f[445, 1, 1] = 0.05
        d = physical(t, v, f, np.array([False, True]))
        self.assertAlmostEqual(d["contact_free_ms"][0], 14 * 1000 / 120)
        self.assertAlmostEqual(d["at_free_bottom_mm"][0], 7.0)
        f[480, 1, 0] = 0.1
        with self.assertRaises(ValueError):
            physical(t, v, f, np.array([False, True]))

    def test_independent_cpu_forward(self):
        from training.waypoint_ppo import PlaceAgent, positions, reference
        from scripts.place_policy_check import weights, reconstruct, generate

        torch.manual_seed(17)
        policy = PlaceAgent()
        n = 8
        reset = positions(n, "probe", 54)
        self.assertTrue(np.array_equal(reset, generate(n, "probe", 54)))
        t = np.zeros((673, n, 15))
        t[:, :, 14] = 1
        t[0, :, 8:10] = reset[:, :2] + [0.3, -0.13]
        t[0, :, 13:15] = np.stack(
            [np.sin(reset[:, 2] / 2), np.cos(reset[:, 2] / 2)], axis=1
        )
        t[:, :, 6] = 0.02
        t[:, :, 7] = -0.02
        t[:, :, 10] = 0.065
        t[384, :, 9] = 0.13
        w = weights(policy.state_dict())
        for method in (
            "policy",
            "mask_xy",
            "mask_yaw",
            "mask_pose",
            "constant",
            "geometry",
            "zero_transfer",
            "zero_release",
        ):
            y = reconstruct(t, w, method)
            expected = []
            with torch.no_grad():
                for j, idx in enumerate((0, 2, 3, 5, 8, 9)):
                    obs = torch.zeros(n, 14)
                    obs[:, :3] = torch.tensor(reset / [0.04, 0.045, np.deg2rad(40)])
                    obs[:, 3:5] = torch.tensor([0.045 / 0.12, 0.04 / 0.07])
                    if idx == 0 and method in ("mask_xy", "mask_pose"):
                        obs[:, :2] = 0
                    if idx == 0 and method in ("mask_yaw", "mask_pose"):
                        obs[:, 2] = 0
                    if idx == 3:
                        obs[:, 5] = (0.043 - 0.025 * expected[1][:, 0]) / 0.07
                    pred = policy.dist(j, obs).mean.tanh()
                    if method in ("constant", "geometry"):
                        pred = reference(
                            idx, obs, aligned=method == "geometry", near=True
                        )
                    if (idx == 5 and method == "zero_transfer") or (
                        idx == 9 and method == "zero_release"
                    ):
                        pred *= 0
                    expected.append(pred)
            self.assertTrue(
                np.allclose(torch.cat(expected, 1).numpy(), y, atol=1e-6), method
            )
