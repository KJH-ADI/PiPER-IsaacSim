import unittest
import numpy as np
from scripts.place_contacts import review


class ContactReview(unittest.TestCase):
    def test_boundaries_and_multiple_sensors(self):
        states = np.zeros((673, 6, 15))
        f = np.zeros((673, 6, 5))
        f[0, :, 2:] = 3  # Initial sample excluded
        f[240, 0, 3] = 1
        f[241, 1, 3] = 1
        f[244, 2, 2:] = 2
        f[430, 3, 4] = 0.2
        f[480, 4, 3] = 2
        f[489, 4, 2] = 3
        f[480, 5, 3] = 0.1
        f[240, 2:4, :2] = 1
        states[240, 3, 10] = 0.09
        hit, x = review(states, f)
        self.assertEqual(hit.tolist(), [True] * 5 + [False])
        self.assertEqual(x["first_by_lift"], 1)
        self.assertEqual(x["after_lift_without_both"], 2)
        self.assertEqual(x["after_lift_with_both_low"], 1)
        self.assertEqual(x["after_lift_with_both_high"], 1)
        self.assertEqual(x["first_release"], 1)
        self.assertEqual(x["first_retract"], 0)
        self.assertEqual(x["tray"], 4)
        self.assertEqual(x["table"], 2)
        self.assertEqual(x["arm_or_residual"], 2)
