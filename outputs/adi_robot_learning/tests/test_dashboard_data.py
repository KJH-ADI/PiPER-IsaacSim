import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import runner
import dashboard_data
from records import put

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Use Kit Python to build recorded arrays")
class TraceReader(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.key = "20261226-080000-abcdef"
        self.folder = Path(self.tmp.name) / self.key
        self.folder.mkdir()
        mock = patch.object(runner, "RUNS", self.folder.parent)
        mock.start()
        self.addCleanup(mock.stop)
        put(self.folder / "state.json", {"status": "completed"})
        put(
            self.folder / "result.json",
            {"task": "place", "episodes": 5, "recorded_methods": ["policy", "initial"]},
        )
        self.t = np.zeros((673, 5, 15), dtype=np.float32)
        self.f = np.zeros((673, 5, 5), dtype=np.float32)
        self.v = np.zeros((673, 5, 6), dtype=np.float32)

    def trace(self, method="policy", index=2):
        return dashboard_data.samples(self.key, method, index)["samples"]

    def test_per_episode_and_contact(self):
        self.t[432, 2, 8:11] = [0.30, 0.13, 0.033]
        self.t[432, 2, 6:8] = [0.02, -0.02]
        self.v[432, 2, :3] = [0, 0.003, 0.004]
        self.f[432, 2] = [1.0, 2.0, 0.2, 0, 0]
        np.savez_compressed(
            self.folder / "replay.npz", states=self.t, force_n=self.f, velocity=self.v
        )
        values = self.trace()
        self.assertEqual(len(values), 673)
        self.assertEqual(values[432], [300, 130, 33, 40, 1, 2, 0.2, 0, 0, 5, 0, 1, 1])
        self.assertEqual(self.trace(index=4)[432], [0] * 13)
        self.t[432, 2, 10] = 0.15
        np.savez_compressed(
            self.folder / "trace_initial.npz",
            states=self.t,
            force_n=self.f,
            velocity=self.v,
        )
        self.assertEqual(self.trace("initial")[432][2], 150)

    def test_bad_input(self):
        for method, index in (
            ("policy", -1),
            ("policy", 5),
            ("../bad", 0),
            ("mask_xy", 1),
            ("initial", True),
        ):
            with self.assertRaises(ValueError):
                self.trace(method, index)
        for t in (
            self.t.astype("f8"),
            self.t[:670],
            self.t.astype(object),
            np.asfortranarray(self.t),
        ):
            np.savez_compressed(
                self.folder / "replay.npz", states=t, force_n=self.f, velocity=self.v
            )
            with self.assertRaises(ValueError):
                self.trace()
        self.t[6, 2, 7] = np.nan
        np.savez_compressed(
            self.folder / "replay.npz", states=self.t, force_n=self.f, velocity=self.v
        )
        with self.assertRaises(ValueError):
            self.trace()

    def test_corner_grip_recheck_keeps_release_and_collision(self):
        from dashboard_data import widths
        from scripts.place_sensitivity import run
        from evaluation.placement import judge
        from scripts.place_policy_check import generate
        import torch

        # Compatible grasps at two widths, plus a broad one, a late release and a tray collision.
        t = self.t
        t[:, :, 6] = 0.030
        t[:, :, 7] = -0.030
        t[:, :, 8:11] = [0.30, 0.13, 0.028]
        t[:, :, 14] = 1
        t[220:400, :, 10] = 0.140
        t[400:433, :, 10] = 0.034
        gaps = np.array([0.040, 0.055, 0.059, 0.055, 0.055], dtype=np.float32)
        t[130:433, :, 6] = gaps / 2
        t[130:433, :, 7] = -gaps / 2
        self.f[130:433, :, :2] = 2
        self.f[480, 3, 1] = 0.04
        self.f[421, 4, 3] = 0.2
        summary = judge(
            torch.from_numpy(t), torch.from_numpy(self.v), torch.from_numpy(self.f)
        )
        records = [
            {key: values[i].item() for key, values in summary.items()} for i in range(5)
        ]
        put(
            self.folder / "result.json",
            {
                "task": "place",
                "evaluation": "piper-place-v3",
                "episodes": 5,
                "recorded_methods": ["policy"],
            },
        )
        put(self.folder / "episodes.json", records)
        np.savez_compressed(
            self.folder / "replay.npz",
            states=self.t,
            force_n=self.f,
            velocity=self.v,
            spawns=generate(5, "development"),
        )
        self.assertEqual([r["code"] for r in records], [0, 1, 1, 1, 1])
        observed = widths(self.key, "policy")
        with patch("scripts.place_sensitivity.folder_for", return_value=self.folder):
            expected = run(self.key)
        self.assertEqual([v[0] for v in observed], [0, 0, 1, 8, 4])
        self.assertEqual([v[0] for v in observed], expected["code"].tolist())
        self.assertEqual(self.trace(index=1)[144][11], 1)
