"""Tray-task contracts, including failures that still leave a cube inside the tray."""

import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import runner
from records import put

try:
    import torch
    import numpy as np
except ModuleNotFoundError:
    torch = None


class Config(unittest.TestCase):
    def test_version_and_mode(self):
        self.assertEqual(runner.validated({"mode": "probe"})["place_version"], 3)
        for d in (
            dict(place_version=4),
            dict(place_version=2.5),
            dict(randomization="roll"),
            dict(split="train"),
            dict(batches=9),
            dict(suite="other"),
            dict(replay_index=-1),
            dict(mode="autorl", task="place"),
        ):
            with self.assertRaises(ValueError):
                runner.validated({"mode": "train"} | d)

    def test_index_and_inheritance(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "RUNS", Path(tmp)):
            key = "20261226-100000-abcdef"
            src = Path(tmp) / key
            src.mkdir()
            cfg = runner.validated(
                dict(
                    mode="train",
                    task="place",
                    envs=32,
                    seed=333,
                    place_version=2,
                    randomization="yaw",
                )
            )
            put(src / "config.json", cfg)
            put(
                src / "result.json",
                dict(task="place", episodes=40, split="development"),
            )
            for name in ("best.pt", "last.pt", "episodes.json", "replay.npz"):
                (src / name).touch()
            for mode in ("evaluate", "resume", "render"):
                c = runner.validated(dict(mode=mode, source=key))
                self.assertEqual(("place", 2), (c["task"], c["place_version"]))
                if mode == "resume":
                    self.assertEqual(
                        ("yaw", 333, 32), (c["randomization"], c["seed"], c["envs"])
                    )
            for mode in ("evaluate", "render"):
                with self.assertRaises(ValueError):
                    runner.validated(
                        dict(mode=mode, source=key, envs=8, batches=5, replay_index=40)
                    )
                runner.validated(
                    dict(mode=mode, source=key, envs=8, batches=5, replay_index=39)
                )

    def test_design(self):
        from scripts.place_study import design, PLAN

        grid = [(c["seed"], c["randomization"]) for tag, c in design()]
        self.assertEqual(len(set(grid)), len(grid))
        self.assertEqual(
            set(grid), {(s, r) for s in PLAN["seeds"] for r in PLAN["labels"]}
        )


@unittest.skipIf(torch is None, "Use Kit Python for physics and learning contracts")
class Placement(unittest.TestCase):
    def valid(self, n=1):
        t = torch.zeros(673, n, 15)
        v = torch.zeros(673, n, 6)
        loads = torch.zeros(673, n, 5)
        t[:, :, 6] = 0.028
        t[:, :, 7] = -0.028
        t[:, :, 8:11] = torch.tensor([0.3, 0.13, 0.028])
        t[:, :, 14] = 1
        t[:200, :, 9] = -0.13
        t[220:400, :, 10] = 0.14
        t[400:433, :, 10] = 0.033
        t[130:433, :, 6:8] *= 0.04 / 0.056
        loads[130:433, :, :2] = 2.0
        return t, v, loads

    def test_every_failure_and_auditor(self):
        from evaluation.placement import judge
        from scripts.place_audit import recalculate

        t, v, f = self.valid(14)
        f[137:143, 1, 0] = 0
        t[233, 2, 10] = 0.085
        f[305:312, 3, 1] = 0
        f[450, 4, 3] = 0.11
        t[332, 5, 10] = 0.095
        t[384, 6, 9] = 0.04
        t[432, 7, 10] = 0.045
        f[480, 8, 1] = 0.03
        v[-120, 9, 5] = 0.41
        t[-1, 10, 9] = 0.166
        t[-1, 10, 13:] = torch.tensor([np.sin(np.pi / 8), np.cos(np.pi / 8)])
        f[5, 11, 2] = 0.2
        f[360, 12, 4] = 0.22
        f[300:306, 13, 1] = 0
        current = judge(t, v, f)
        self.assertEqual(current["code"].tolist(), [*range(10), 9, 4, 4, 0])
        self.assertTrue(current["stable"][3:9].all())
        self.assertFalse(current["transport"][6])
        self.assertTrue(current["success"][13])
        self.assertEqual(int(current["drop"].sum()), 1)
        for version in ("piper-place-v1", "piper-place-v2", "piper-place-v3"):
            result = judge(t, v, f, version)
            flags = recalculate(t.numpy(), v.numpy(), f.numpy(), version)
            for label, value in flags.items():
                self.assertEqual(result[label].tolist(), value.tolist(), label)
            self.assertEqual(
                result["success"][6:8].tolist(), [version.endswith("v1")] * 2
            )
        with self.assertRaises(ValueError):
            judge(t[:640], v, f)
        with self.assertRaises(ValueError):
            judge(t, v, f, "unknown")

    def test_randomization(self):
        from training.waypoint_ppo import positions, RANGE

        seed, step = 42, 17
        full = positions(2048, "train", seed, step)
        self.assertTrue((np.abs(full) < np.array(RANGE)).all())
        self.assertTrue((np.max(full, 0) > 0.97 * np.array(RANGE)).all())
        self.assertTrue((np.min(full, 0) < -0.97 * np.array(RANGE)).all())
        self.assertFalse(np.array_equal(full, positions(2048, "train", seed, step + 1)))
        for name, mask in {
            "xy_yaw": [1, 1, 1],
            "fixed": [0, 0, 0],
            "xy": [1, 1, 0],
            "yaw": [0, 0, 1],
        }.items():
            self.assertTrue(
                np.array_equal(
                    full * mask, positions(len(full), "train", seed, step, name)
                )
            )
            self.assertTrue(
                np.array_equal(
                    positions(64, "development", seed, step, name),
                    positions(64, "development"),
                )
            )
        poses = [
            positions(4, split, seed, 0).tobytes()
            for split in ("train", "development", "probe", "test")
        ]
        self.assertEqual(len(set(poses)), 4)

    def test_all_policy_heads_learn(self):
        from training.waypoint_ppo import PlaceAgent, SIZES

        torch.manual_seed(42)
        policy = PlaceAgent()
        opt = torch.optim.Adam(policy.parameters(), lr=0.003)
        data = []
        before = [net[-1].weight.detach().clone() for net in policy.actor]
        with torch.no_grad():
            for i, dim in enumerate(SIZES):
                x = torch.randn(64, 14)
                d = policy.dist(i, x)
                a = d.sample()
                self.assertEqual(tuple(a.shape), (64, dim))
                x2 = x.clone()
                x2[:, : 3 if i else 0] = 0
                if not i:
                    x2[:, 3:] = 0
                self.assertTrue(torch.equal(d.mean, policy.dist(i, x2).mean))
                data.append(
                    (x, a, d.log_prob(a).sum(1), policy.value[i](x[:, :7]).flatten())
                )
        kl = policy.update(opt, data, torch.randn(6, 64))
        self.assertTrue(0 <= kl < 10)
        for net, prev in zip(policy.actor, before):
            self.assertFalse(torch.equal(net[-1].weight, prev))
