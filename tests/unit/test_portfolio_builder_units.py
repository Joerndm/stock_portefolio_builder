"""Unit tests for portfolio_builder weight cap helper."""

import unittest

import portfolio_builder


class TestPortfolioBuilderWeightCap(unittest.TestCase):
    def test_small_universes_stay_feasible_and_non_degenerate(self):
        for n in (2, 3, 4):
            cap = portfolio_builder._compute_max_weight(n)
            self.assertGreater(n * cap, 1.0, f"n={n} cap={cap} must exceed 1.0/n")
            self.assertLessEqual(cap, 1.0)

        self.assertAlmostEqual(portfolio_builder._compute_max_weight(2), 0.75)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(3), 0.50)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(4), 0.375)

    def test_standard_universes_preserve_existing_weight_caps(self):
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(5), 0.25)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(8), 0.25)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(10), 0.20)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(25), 0.08)
        self.assertAlmostEqual(portfolio_builder._compute_max_weight(50), 0.05)


if __name__ == "__main__":
    unittest.main()
