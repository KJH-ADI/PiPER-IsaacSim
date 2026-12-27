import unittest

from webapp import video_range
from scripts.place_movies import choose


class Video(unittest.TestCase):
    def test_select_poses_without_results(self):
        poses = [
            [0.00, 0.0, 0.0],
            [-0.035, -0.04, -0.664],
            [0.035, 0.04, 0.664],
            [-0.028, 0.035, 0.209],
            [0.01, 0.02, 0.05],
        ]
        self.assertEqual(choose(poses), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            choose(poses[:3])
        self.assertEqual(len(set(choose([[0, 0, 0]] * 5))), 4)

    def test_range(self):
        self.assertIsNone(video_range(None, 300))
        for header, pair in (
            ("bytes=0-1", (0, 1)),
            ("bytes=9-", (9, 299)),
            ("bytes=-22", (278, 299)),
            ("bytes=20-333", (20, 299)),
            ("bytes=-500", (0, 299)),
        ):
            self.assertEqual(video_range(header, 300), pair)
        for header in (
            "bytes=-",
            "bytes=9-8",
            "bytes=300-",
            "bytes=-0",
            "bytes=0-7,32-",
            "units=2-15",
        ):
            with self.assertRaises(ValueError):
                video_range(header, 300)
