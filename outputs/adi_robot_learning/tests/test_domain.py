"""CPU contracts for the v4.1 domain sampler, controls and contact interlock."""

import unittest
import numpy as np
import torch
from domain import cases, criteria, audit, config, fixtures, policy
from goals import plan
from perception.runner import camera_request
from perception.measure import (
    FOCAL,
    HEIGHT,
    PIX,
    RES,
    measure,
    scores,
    classify,
    prototypes,
)
from domain_view import trace


class TestSampling(unittest.TestCase):
    def test_coverage(self):
        for name, ranges in cases.SPEC["profiles"].items():
            a = cases.dataset(128, "probe", 73512, 5, name)
            np.testing.assert_equal(a, cases.dataset(128, "probe", 73512, 5, name))
            b = cases.dataset(128, "probe", 73512, 6, name)
            np.testing.assert_equal(a[:, :4], b[:, :4])
            self.assertTrue(np.all(a[:, 4:10] != b[:, 4:10]))
            for i in [10, 11]:
                self.assertEqual(np.bincount(a[:, i].astype(int)).tolist(), [16] * 8)
            for value, (lo, hi) in zip(
                [
                    *(1000 * a[:, :4]).T,
                    300 + 1000 * a[:, 4],
                    -130 + 1000 * a[:, 5],
                    np.rad2deg(a[:, 6]),
                    1000 * a[:, 7],
                    a[:, 8],
                    a[:, 9] / a[:, 8],
                ],
                [
                    *(ranges[key + "_mm"] for key in cases.DIMS),
                    *cases.SPEC["pose"].values(),
                    ranges["mass_g"],
                    ranges["mu_s"],
                    ranges["mu_ratio"],
                ],
            ):
                ordered = np.sort((value - lo) * len(value) / (hi - lo))
                self.assertTrue((abs(ordered - np.arange(len(a)) - 0.5) < 0.5001).all())
            self.assertTrue((a[:, 9] < a[:, 8]).all())
            self.assertGreater(len(np.unique(a[:, :4], axis=0)), 120)

    def test_matched_training_dev_and_fixed(self):
        for i in [1, 10, 65]:
            mixed = cases.training_data(128, 101, i)
            fixed = cases.training_data(128, 101, i, variant="nominal")
            np.testing.assert_equal(mixed[96:], fixed[96:])
            np.testing.assert_equal(mixed[96:], cases.training_data(128, 7, 9)[96:])
            np.testing.assert_equal(mixed[:, 4:7], fixed[:, 4:7])
            np.testing.assert_equal(mixed[:, 10:], fixed[:, 10:])
            self.assertEqual(len(np.unique(fixed[:96, :4], axis=0)), 1)
            self.assertEqual(len(np.unique(mixed[:96, :4], axis=0)), 96)

    def test_paired_evaluation(self):
        settings = dict(envs=128, seed=12, profile="standard")
        s = cases.evaluation_data(dict(settings, split="sweep")).reshape(32, 4, 12)
        np.testing.assert_equal(s[:, :, :7], np.repeat(s[:, :1, :7], 4, axis=1))
        np.testing.assert_equal(s[:, :, 10:], np.repeat(s[:, :1, 10:], 4, axis=1))
        np.testing.assert_allclose(
            s[0, :, 7:9], [[0.025, 0.2], [0.025, 1.15], [0.16, 0.2], [0.16, 1.15]]
        )
        np.testing.assert_allclose(s[:, :, 9], s[:, :, 8] * 0.8, atol=1e-7)
        c = cases.evaluation_data(dict(settings, split="vision"))
        np.testing.assert_equal(c[::2, :10], c[1::2, :10])
        self.assertTrue(np.all(c[::2, 10] == c[::2, 11]))
        self.assertTrue(np.all(c[1::2, 10] != c[1::2, 11]))
        self.assertTrue(np.all(c[::2, 10:] != c[1::2, 10:]))

    def test_aligned_dimensions_and_inertia(self):
        a = cases.dataset(32, "probe", 333, 0)
        for row in a:
            d, w, h, z = row[:4]
            m = {name: (np.array(size), pos) for name, size, pos in fixtures.parts(row)}
            self.assertEqual(set(m), set(fixtures.REPLAY))
            np.testing.assert_allclose(m["Block"][0], [d] * 3)
            np.testing.assert_allclose(m["TrayFloor"][0], [w + 0.016, h + 0.016, 0.008])
            for j, axis in enumerate("XY"):
                n, p = (m["Tray" + axis + sign] for sign in "mp")
                self.assertAlmostEqual(p[1][j] - n[1][j] - 0.008, row[1 + j])
                self.assertAlmostEqual(n[1][2] + n[0][2] / 2, z)
        rb = np.zeros((32, 14))
        rb[:, 0] = a[:, 0]
        rb[:, 1:4] = a[:, 7:10]
        rb[:, [4, 8, 12]] = (a[:, 7] * a[:, 0] ** 2 / 6)[:, None]
        audit.verify_material(a, rb)
        for j in [0, 1, 2, 3, 4, 5, 8, 12, 13]:
            fault = rb.copy()
            fault[0, j] += 0.00002
            with self.assertRaises(ValueError):
                audit.verify_material(a, fault)


class TestInterlock(unittest.TestCase):
    def setUp(self):
        n = 12
        self.t = torch.zeros(673, n, 15)
        self.t[:, :, 14] = 1
        self.t[:, :, 6:8] = torch.tensor([0.02, -0.02])
        self.t[:, :, 8:11] = torch.tensor([0.3, 0.13, 0.119])
        self.f = torch.zeros(673, n, 5)
        self.f[:, :, :2] = 1.0
        self.shape = torch.tensor([[0.04, 0.16, 0.12, 0.078]] * n)
        self.v = torch.zeros(673, n, 6)

    def test_first_causal_trigger(self):
        t, f = self.t, self.f
        f[137:139, 0, 0] = 0  # six of eight and last OK
        f[137:140, 1, 0] = 0
        f[144, 2, 1] = 0
        t[144, 3, 6] = 0.01  # incompatible aperture despite both forces
        f[178:182, 4, 0] = 0  # four consecutive misses are tolerated
        f[172:177, 5, 1] = 0
        f[240, 6, 0] = 0.02
        t[236, 7, 10] = 0.099  # above 90 mm but insufficient bottom clearance
        f[310:315, 8, 0] = 0
        f[395:400, 9, 0] = 0
        f[432, 10, 0] = 0
        f[433:, 11, 1] = 0  # normal release after the gate
        reasons = torch.zeros(12, dtype=torch.long)
        ticks = torch.full_like(reasons, -1)
        for k in range(144, 433):
            y = criteria.gate(k, t[: k + 1], f[: k + 1], self.shape)
            trigger = (reasons == 0) & (y != 0)
            reasons[trigger] = y[trigger]
            ticks[trigger] = k
        self.assertEqual(
            ticks.tolist(), [-1, 144, 144, 144, -1, 176, 240, 240, 314, 399, 432, -1]
        )
        self.assertEqual(reasons.tolist(), [0, 1, 1, 1, 0, 2, 2, 3, 4, 5, 5, 0])
        u, r = audit.first_stop(
            t.numpy(),
            f.numpy(),
            self.shape[:, 0].numpy(),
            self.shape[:, 3].numpy(),
            True,
        )
        np.testing.assert_equal(u, ticks.numpy())
        np.testing.assert_equal(r, reasons.numpy())
        u, r = audit.first_stop(
            t.numpy(),
            f.numpy(),
            self.shape[:, 0].numpy(),
            self.shape[:, 3].numpy(),
            False,
        )
        self.assertTrue(np.all(u == -1) and np.all(r == 0))
        for k in [143, 433]:
            with self.assertRaises(ValueError):
                criteria.gate(k, t, f, self.shape)

    def test_stability_is_only_one_gate(self):
        t, f = self.t, self.f
        t[432:, :, 10] = 0.028
        t[433:, :, 6:8] = torch.tensor([0.034, -0.034])
        f[433:, :, :2] = 0
        f[200, 1, 3] = 0.101
        f[480, 2, 0] = 0.021
        t[480, 3, 6] = 0.009
        self.v[-120, 4, 1] = 0.03
        self.v[-121, 5, 2] = 0.03
        t[-1, 6, 8] = 0.365
        t[432, 7, 10] = 0.042
        f[320:325, 8, 0] = 0
        t[150:, 9, 14] = 1
        t[315, 9, 10] = 0.094
        self.v[-1, 10, 4] = 0.5
        f[137:145, 11, 0] = 0
        n = t.shape[1]
        x = criteria.judge(
            t,
            self.v,
            f,
            self.shape,
            torch.zeros(n, dtype=torch.long),
            torch.full((n,), -1),
            torch.ones(n, dtype=torch.bool),
        )
        self.assertEqual(x["code"].tolist(), [0, 4, 8, 8, 9, 0, 9, 7, 3, 5, 9, 1])
        self.assertGreater(x["stable"].sum(), x["success"].sum())
        rows = np.zeros((n, 12))
        rows[:, :4] = self.shape.numpy()
        y, metrics = audit.recalculate(
            t.numpy(), self.v.numpy(), f.numpy(), rows, self.shape.numpy(), False
        )
        for k in [*criteria.EVENTS, "abort", "code", "abort_tick"]:
            np.testing.assert_equal(y[k], x[k].numpy(), err_msg=k)
        for k, v in metrics.items():
            np.testing.assert_allclose(v, x[k].numpy(), atol=0.0001, err_msg=k)

    def test_marker_sensitivity(self):
        a = cases.dataset(64, "probe", 92, 1)
        inp = torch.zeros((64, 14))
        shape = torch.as_tensor(a[:, :4].copy())
        x = policy.observed(inp, shape)
        self.assertEqual(tuple(x.shape), (64, 18))
        for j in range(6):
            out = policy.geometry(j, x, shape)
            self.assertTrue(torch.all((abs(out) <= 1) & torch.isfinite(out)))
        span = 0.034 - 0.024 * policy.geometry(1, x, shape).flatten()
        self.assertTrue(torch.all(span < shape[:, 0]))
        gap = 0.045 + 0.023 * policy.geometry(5, x, shape).flatten()
        self.assertTrue(torch.all(gap > shape[:, 0] + 0.004))


class TestPublicControls(unittest.TestCase):
    def test_command_boundaries(self):
        for bad in [
            dict(action="benchmark"),
            dict(guard=False),
            dict(camera_id="x"),
            dict(envs=10),
            dict(seed=True),
            dict(profile="unknown"),
            dict(lr=float("nan")),
            dict(iterations=101),
            dict(batches=0),
            dict(source="/tmp"),
            dict(action="resume", source="../"),
            dict(action="guard", source="/"),
        ]:
            with self.assertRaises(ValueError):
                config.validate(bad)
        a = config.validate(dict(action="pilot", batches=5, envs=16))
        self.assertEqual(len(a["schedule"]), 12)
        self.assertEqual(
            {g["fault"] for g in a["schedule"]},
            {"none", "miss", "short", "slip", "lift_slip", "lower_slip"},
        )
        self.assertTrue(all(s["guard"] for s in config.schedule([config.arm()], 5)))
        self.assertEqual(plan("크기와 마찰이 다른 큐브 학습")["action"], "train")
        self.assertEqual(plan("큐브 색상과 크기 비교")["action"], "compare")
        self.assertEqual(plan("파지 실패 운반 중단")["action"], "guard")
        with self.assertRaises(ValueError):
            plan("실물 로봇 파지 실패 점검")
        with self.assertRaises(ValueError):
            camera_request(True, 16)
        with self.assertRaises(ValueError):
            trace("../bad", 1, 1)


class TestCamera(unittest.TestCase):
    @staticmethod
    def render(row):
        d, w, l, h, dx, dy, a, _, _, _, c, b = row
        depths = np.full((RES, RES), HEIGHT, dtype="f4")
        color = np.zeros((RES, RES, 3), dtype=np.uint8)
        for z in [h, d + 0.001]:
            u = PIX[None, :] * (HEIGHT - z) / FOCAL
            v = -PIX[:, None] * (HEIGHT - z) / FOCAL
            if z == h:
                mask = (
                    (abs(u) < w / 2 + 0.008)
                    & (abs(v - 0.13) < l / 2 + 0.008)
                    & ((abs(u) >= w / 2) | (abs(v - 0.13) >= l / 2))
                )
                label = b
            else:
                local = ((u - dx) + 1j * (v + 0.13 - dy)) * np.exp(-1j * a)
                mask = (abs(local.real) < d / 2) & (abs(local.imag) < d / 2)
                label = c
            color[mask] = np.array(cases.rgb(label)) * 255
            depths[mask] = HEIGHT - z
        return depths, color

    def test_no_color_dependency(self):
        rows = cases.evaluation_data(
            dict(envs=16, split="vision", profile="standard", seed=39835)
        )
        vals, extras = [], []
        for r in rows:
            depth, color = self.render(r)
            estimate, extra = measure(depth, color)
            vals.append(estimate)
            extras.append(extra)
        shared = np.stack(vals)
        np.testing.assert_equal(shared[::2], shared[1::2])
        stats = scores(rows, shared)
        for desc, v in stats.items():
            self.assertLess(v["max"], 1.0, desc)
        refs = prototypes(extras, rows)
        np.testing.assert_equal(classify(extras, refs), rows[:, 10:12])
        with self.assertRaises(ValueError):
            measure(np.zeros_like(depth), color)
        with self.assertRaises(ValueError):
            measure(depth[:1], color)
