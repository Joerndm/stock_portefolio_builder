"""Weight-cap helper for small versus large universes."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from portfolio_config import max_weight_for_universe


class TestMaxWeightForUniverse(unittest.TestCase):
    def test_four_names_leave_frontier_slack(self):
        cap = max_weight_for_universe(4)
        self.assertGreater(cap, 0.25)
        self.assertAlmostEqual(cap, 0.40, places=6)
        self.assertGreater(4 * cap, 1.0)

    def test_ten_names_keep_default_quarter_cap(self):
        self.assertAlmostEqual(max_weight_for_universe(10), 0.25, places=6)

    def test_two_names_stay_under_hard_cap_with_slack(self):
        cap = max_weight_for_universe(2)
        self.assertLessEqual(cap, 0.70)
        self.assertGreater(2 * cap, 1.0)


if __name__ == "__main__":
    unittest.main()
