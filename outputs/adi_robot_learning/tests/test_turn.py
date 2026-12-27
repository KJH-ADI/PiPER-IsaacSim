import unittest
import numpy as np
import torch
from scripts.turn_worker import first_input
from scripts.turn_study import N, GROUPS, blocks, poses, stem
from scripts.turn_audit import nearest_side, check_actions
from scripts.place_policy_check import head, weights, reconstruct, SCALE
from training.waypoint_ppo import PlaceAgent


class FullTurn(unittest.TestCase):
    def test_coverage_and_order(self):
        p = poses()
        self.assertEqual(p.shape, (384, 3))
        np.testing.assert_equal(p, poses())
        self.assertEqual(len(np.unique(p, axis=0)), 384)
        self.assertTrue((np.abs(p) <= [0.04, 0.045, np.pi]).all())
        self.assertGreater(np.abs(nearest_side(p[:, 2])).max(), np.deg2rad(40))
        self.assertTrue(
            (np.histogram(p[:, 2], bins=8, range=(-np.pi, np.pi))[0] > 0).all()
        )
        groups = list(blocks())
        self.assertEqual(len(groups), GROUPS)
        self.assertEqual(len({stem(i, name, s) for i, name, s, _ in groups}), 78)
        for i, name, s, tag in groups:
            if name == "raw":
                self.assertIn((i, "xy_yaw", s, tag), groups)

    def test_angle_encoding_and_ties(self):
        deg = np.array([-180, -135, -90, -46, -45, -20, 0, 30, 45, 80, 90, 135, 179.9])
        expected = np.array([0, -45, 0, 44, -45, -20, 0, 30, -45, -10, 0, -45, -0.1])
        original = torch.randn(len(deg), 14, dtype=torch.float64)
        original[:, 2] = torch.tensor(deg / 40)
        adjusted = first_input(original)
        np.testing.assert_allclose(adjusted[:, 2] * 40, expected, atol=1e-9)
        np.testing.assert_allclose(
            np.rad2deg(nearest_side(np.deg2rad(deg))), expected, atol=1e-9
        )
        np.testing.assert_allclose(original[:, 2] * 40, deg, atol=1e-9)
        torch.testing.assert_close(original, first_input(original, True))
        torch.testing.assert_close(original[:, :2], adjusted[:, :2])
        torch.testing.assert_close(original[:, 3:], adjusted[:, 3:])

    def test_all_weights_and_reference(self):
        p = poses()[:N].astype("f8")
        t = np.zeros((673, N, 15))
        t[0, :, 8:10] = p[:, :2] + [0.3, -0.13]
        t[0, :, 13] = np.sin(p[:, 2] / 2)
        t[0, :, 14] = np.cos(p[:, 2] / 2)
        w = weights(PlaceAgent().state_dict())
        for name in ("geometry", "raw", "xy_yaw"):
            encoded = first_input(
                torch.tensor(p / SCALE, dtype=torch.float32), name == "raw"
            ).numpy()
            if name == "geometry":
                a = reconstruct(t, w, "geometry")
                a[:, 2] = encoded[:, 2] * 40 / 48
            else:
                a = reconstruct(t, w, "policy")
                a[:, :3] = head(w, 0, encoded)
            self.assertLess(check_actions(t, name, w, encoded, a), 2e-5)
            with self.assertRaises(ValueError):
                check_actions(t, name, w, encoded[::-1], a)
            a[0, 8] += 0.01
            with self.assertRaises(ValueError):
                check_actions(t, name, w, encoded, a)
