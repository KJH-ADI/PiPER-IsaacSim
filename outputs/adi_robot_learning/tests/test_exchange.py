"""Checks for the inference-only, matched-seed release experiment."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from domain.policy import Agent
from scripts import domain_exchange as ex


class TestExchange(unittest.TestCase):
    def setUp(self):
        self.a = Agent().state_dict()
        self.b = {k: torch.ones_like(v) + v for k, v in self.a.items()}

    def test_release_actor_only(self):
        mixed = ex.exchange(self.a, self.b)
        Agent().load_state_dict(mixed, strict=True)
        self.assertEqual(len(mixed), 54)
        replaced = [k for k, v in mixed.items() if not torch.equal(self.a[k], v)]
        self.assertEqual(len(replaced), 4)
        for name, t in mixed.items():
            self.assertTrue(
                torch.equal(
                    t, self.b[name] if name.startswith("actor.5.") else self.a[name]
                )
            )
            self.assertTrue(torch.equal(self.b[name], self.a[name] + 1))

    def test_reject_incomplete_incompatible_weights(self):
        for k in ("actor.5.0.weight", "actor.2.0.bias", "logstd.4"):
            self.assertIn(k, self.b)
            with self.assertRaises(ValueError):
                ex.exchange(self.a, {n: v for n, v in self.b.items() if n != k})
            with self.assertRaises(ValueError):
                ex.exchange(self.a, self.b | {k: self.b[k].double()})
            with self.assertRaises(ValueError):
                ex.exchange(self.a, self.b | {k: self.b[k].unsqueeze(1)})
        with self.assertRaises(ValueError):
            ex.exchange(
                {"actor.5.weight": torch.ones(1)}, {"actor.5.weight": torch.ones(1)}
            )

    def test_no_mixed_seeds(self):
        sig = {"source": {"standard": {"7": "a"}, "stress": {"7": "b"}}}
        with patch.object(
            ex,
            "arm",
            side_effect=[dict(method="ppo", seed=7), dict(method="ppo", seed=42)],
        ):
            with self.assertRaisesRegex(ValueError, "wrong parent"):
                ex.recipe(sig, ex.FORWARD, 7)

    def test_aborted_pairs_not_counted_in_opening(self):
        flags = (
            "success",
            "collision",
            "drop",
            "detached",
            "aborted",
            "lowered",
            "lift",
            "transport",
            "grasp",
        )
        d = {k: np.zeros((1, 3), dtype=bool) for k in flags}
        d["actions"] = np.zeros((1, 3, 9))
        d["abort_tick"] = np.array([[60, -1, -1]])
        e = {k: v.copy() for k, v in d.items()}
        e["abort_tick"] = np.array([[-1, 65, -1]])
        e["actions"][0, :, -1] = [1, 1, 0.5]
        e["success"][0, 2] = True
        stats, pre = ex.compare(d, e, ex.FORWARD, "stress", "stress")
        self.assertEqual(stats[0]["paired_trials"], 3)
        self.assertEqual(stats[0]["b_more"], 1)
        self.assertEqual(pre["first8_max"], 0)
        self.assertEqual(pre["both_released"], 1)
        self.assertAlmostEqual(pre["target_gap_change_mm"], 11.5)
