"""Check the independent supplemental protocol without launching Isaac or a robot."""

import unittest
from collections import Counter

import numpy as np
import torch

from scripts.edge_cases import (
    poses,
    perturbation,
    signs,
    cells,
    stem,
    agent_type,
    ERRORS,
    N,
)
from scripts.edge_audit import action_check
from scripts.place_policy_check import weights, reconstruct, head
from training.waypoint_ppo import PlaceAgent


class EdgeCases(unittest.TestCase):
    def test_physical_grid(self):
        points = poses()
        self.assertEqual(len(np.unique(points, axis=0)), N)
        self.assertEqual(len(np.unique(points[:, :2], axis=0)), 16)
        ext = np.isclose(np.abs(points[:, :2]), [0.04, 0.045])
        self.assertTrue(np.all(ext.any(1)))
        self.assertEqual(ext.all(1).sum(), 32)
        self.assertEqual(
            np.unique(np.round(np.rad2deg(points[:, 2]))).tolist(),
            [-40, -30, -20, -10, 10, 20, 30, 40],
        )
        self.assertEqual(len(np.unique(signs(), axis=0)), 8)
        self.assertEqual(
            np.unique(signs(), axis=0, return_counts=True)[1].tolist(), [16] * 8
        )
        np.testing.assert_allclose(
            perturbation("both5") * [40, 45, 40], signs() * 5, atol=1e-6
        )
        np.testing.assert_allclose(
            perturbation("xy5") + perturbation("yaw5"), perturbation("both5")
        )
        np.testing.assert_allclose(perturbation("both10"), 2 * perturbation("both5"))
        self.assertEqual(float(perturbation("xy_yaw").max()), 0.0)

    def test_condition_identity(self):
        schedule = list(cells())
        self.assertEqual(len(schedule), 46)
        self.assertEqual(len({stem(c, s) for c, s, t in schedule}), 46)
        self.assertEqual(Counter(c for c, s, t in schedule)["geometry"], 1)
        for label, seed, tag in schedule:
            if label in ERRORS:
                self.assertEqual(tag, f"{seed}-xy_yaw")

    def test_only_the_first_actor_changes(self):
        torch.manual_seed(7)
        source = PlaceAgent().eval()
        perturbed = agent_type()().eval()
        perturbed.load_state_dict(source.state_dict())
        perturbed.offset = torch.from_numpy(perturbation("both10"))
        obs = torch.randn(N, 14)
        copy = obs.clone()
        copy[:, :3] += perturbed.offset
        expected = source.dist(0, copy).mean
        torch.testing.assert_close(perturbed.dist(0, obs).mean, expected)
        self.assertFalse(torch.allclose(expected, source.dist(0, obs).mean))
        for j in range(1, 6):
            torch.testing.assert_close(
                perturbed.dist(j, obs).mean, source.dist(j, obs).mean
            )
        torch.testing.assert_close(obs[:, :3], copy[:, :3] - perturbed.offset)

    def test_independent_actor_checker_rejects_transposed_errors(self):
        points = poses()
        t = np.zeros((673, N, 15))
        t[0, :, 8:10] = points[:, :2] + [0.3, -0.13]
        t[0, :, 13] = np.sin(points[:, 2] / 2)
        t[0, :, 14] = np.cos(points[:, 2] / 2)
        w = weights(PlaceAgent().state_dict())
        a = reconstruct(t, w, "policy")
        d = perturbation("both20")
        a[:, :3] = head(w, 0, points / [0.04, 0.045, np.deg2rad(40)] + d)
        self.assertLess(action_check(t, "policy", w, d, a), 2e-5)
        with self.assertRaises(ValueError):
            action_check(t, "policy", w, d[::-1], a)
