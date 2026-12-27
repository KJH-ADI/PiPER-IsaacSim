"""Host-only interface tests. No simulator, networking or robot access."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from autorl.search import candidate, validate
import runner
from records import put


class Contracts(unittest.TestCase):
    def test_reject_unsafe_input(self):
        for data in [
            dict(mode="real"),
            dict(can="can0"),
            dict(envs=128.1),
            dict(iterations=True),
            dict(iterations=101),
            dict(rounds=5),
            dict(span_mm=50),
            dict(lr=float("nan")),
            dict(goal="   "),
            dict(mode="train", lift=0, grasp=0, reach=0),
            dict(mode="evaluate", source="../best.pt"),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                runner.validated(data)

    def test_resume_inherits_active_parameters(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "RUNS", Path(tmp)):
            key = "20261226-123456-abcdef"
            folder = runner.folder_for(key)
            folder.mkdir()
            put(
                folder / "config.json",
                runner.DEFAULTS | dict(mode="autorl", envs=16, span_mm=24),
            )
            (folder / "last.pt").touch()
            put(folder / "last_meta.json", dict(params=dict(grasp=3.15)))
            c = runner.validated(dict(mode="resume", source=key, envs=64, iterations=5))
            self.assertEqual(
                (c["envs"], c["span_mm"], c["grasp"], c["iterations"]),
                (16, 24, 3.15, 5),
            )
            with self.assertRaises(ValueError):
                runner.validated(dict(mode="evaluate", source=key))

    def test_search_split(self):
        for axis in ("reward", "lr"):
            c = runner.validated(dict(mode="autorl", search=axis))
            initial = {k: c[k] for k in ("lr", "reach", "grasp", "lift")}
            feedback = dict(
                params=initial, failures={"no_hold": 1, "low_or_unstable": 5}
            )
            other = candidate(c, feedback, 2)
            self.assertEqual(
                {k for k in c if c[k] != other[k]}, {"lr" if axis == "lr" else "lift"}
            )
            self.assertEqual(candidate(c, None, 1), c)
        for payload in [
            dict(lr=0.001),
            dict(lift="code"),
            {},
            dict(grasp=9),
            dict(hold=True),
            dict(score=0),
        ]:
            with self.assertRaises(ValueError):
                validate(payload, "reward")

    def test_single_worker(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "RUNTIME", Path(tmp)):
            with runner.getlock():
                self.assertIsNone(runner.getlock())
            with runner.getlock() as handle:
                self.assertFalse(handle.closed)


class TaskSelection(unittest.TestCase):
    def test_known_goals(self):
        from goals import plan, EXAMPLES

        variants = [runner.validated(plan(text)) for text in EXAMPLES]
        self.assertEqual(
            [v["mode"] for v in variants],
            ["scene", "pick", "train", "autorl", "autorl", "train"],
        )
        self.assertEqual(variants[-2]["search"], "lr")
        self.assertEqual(variants[-1]["task"], "place")
        self.assertEqual(plan("큐브 트레이 이송 학습 위치만")["randomization"], "xy")
        for text in (
            "실물 큐브 집기",
            "여러 큐브를 옮겨 줘",
            "트레이 보상 자동 탐색",
            "다른 연구",
            "큐브 보상 학습률 자동 비교",
        ):
            with self.assertRaises(ValueError):
                plan(text)


class ProposalContext(unittest.TestCase):
    def test_provider_cannot_mutate_original(self):
        from autorl.search import proposal_input

        class TestProvider:
            def propose(self, feedback, axis, number):
                feedback["params"]["lr"] = 0.01
                feedback["params"]["code"] = "ignored"
                feedback["curve"].clear()
                return {"lift": 6}

        config = runner.validated(dict(mode="autorl"))
        data = dict(
            params={k: config[k] for k in ("reach", "grasp", "lift", "lr")},
            best_round=1,
        )
        info = proposal_input(config, data, [{"round": 1}, {"round": 2}])
        version = candidate(config, info, 2, TestProvider())
        self.assertEqual(version, config | {"lift": 6})
        self.assertEqual(info["curve"], [{"round": 1}])
