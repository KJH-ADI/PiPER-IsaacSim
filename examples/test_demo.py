"""Run with python examples/test_demo.py in the demo environment."""
import sys
import unittest
from unittest.mock import patch

from demo import simulate
from viewer import render


class Replay(unittest.TestCase):
    def test_replay(self):
        result = simulate()
        self.assertEqual(result["status"], "REPLAY_COMPLETE")
        self.assertLess(result["point"]["error"], 1)
        self.assertAlmostEqual(result["point"]["yaw"], 4, delta=2)
        self.assertEqual(result["point"]["votes"], 5)
        steps = result["steps"]
        self.assertEqual([s["action"] for s in steps],
                         "approach descend close lift carry open home".split())
        self.assertEqual([s["pct"] for s in steps], [20, 5, None, 5, 5, None, 20])
        self.assertEqual(steps[0]["q"], steps[3]["q"])
        self.assertEqual(steps[-1]["q"], [-4, 0, 0, 0, 19, 0])
        self.assertEqual(render(result).count("<details"), 7)
        self.assertFalse({"hardware.device", "piper_sdk", "pyrealsense2", "PyQt5"} & set(sys.modules))

    def test_no_depth(self):
        result = simulate("no-depth")
        self.assertEqual(result["status"], "BLOCKED_DEPTH")
        self.assertEqual(result["steps"], [])
        self.assertNotIn("<details", render(result))

    def test_no_grip(self):
        result = simulate("no-grip")
        self.assertEqual(result["status"], "HOLD_GRIP")
        self.assertEqual([s["action"] for s in result["steps"]], ["approach", "descend", "close"])
        self.assertIn("인양 보류", render(result))

    def test_pose_validation_error_stops_replay(self):
        with patch("demo.parse", side_effect=ValueError("pose validation failed")):
            with self.assertRaisesRegex(ValueError, "pose validation"):
                simulate()


if __name__ == "__main__":
    unittest.main()
