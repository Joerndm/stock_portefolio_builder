"""Unit tests for short-horizon forecast scoring and rail-pin flags."""

import os
import sys
import types
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from prediction_runtime_controls import path_score_from_horizons, score_forecast_path


def _cfg(**overrides):
    values = {
        "max_horizon_return": 0.25,
        "rail_pin_return": 0.20,
        "short_horizon_days": 10,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


class TestScoreForecastPath(unittest.TestCase):
    def test_pins_exact_abs_cap_walk(self):
        start = 308.63
        prices = [start * (1.25 ** ((i + 1) / 90)) for i in range(90)]
        prices[-1] = start * 1.25
        future = pd.DataFrame({"close_Price": prices})
        scored = score_forecast_path(future, last_actual_price=start, prediction_config=_cfg())
        self.assertTrue(scored["pinned_to_abs_cap"])
        self.assertTrue(scored["pinned_to_rail"])
        self.assertFalse(scored["ranking_eligible"])
        self.assertEqual(scored["path_shape"], "pinned_up")
        self.assertEqual(scored["forecast_return_pct"], 25.0)

    def test_pins_monotonic_20_percent_z_envelope(self):
        start = 194.83
        prices = [start * (0.80 ** ((i + 1) / 90)) for i in range(90)]
        prices[-1] = start * 0.80
        future = pd.DataFrame({"close_Price": prices})
        scored = score_forecast_path(future, last_actual_price=start, prediction_config=_cfg())
        self.assertFalse(scored["pinned_to_abs_cap"])
        self.assertTrue(scored["pinned_to_rail"])
        self.assertFalse(scored["ranking_eligible"])
        self.assertEqual(scored["path_shape"], "pinned_down")
        self.assertEqual(scored["forecast_return_pct"], -20.0)

    def test_interior_wiggle_is_ranking_eligible(self):
        start = 1634.4
        prices = [1628.5, 1610.0, 1595.0, 1615.0, 1623.1]
        future = pd.DataFrame({"close_Price": prices, "1D": [-0.0036, -0.0114, -0.0093, 0.0125, 0.0050]})
        scored = score_forecast_path(future, last_actual_price=start, prediction_config=_cfg(short_horizon_days=5))
        self.assertFalse(scored["pinned_to_rail"])
        self.assertTrue(scored["ranking_eligible"])
        self.assertEqual(scored["path_shape"], "two_way")
        self.assertEqual(scored["short_horizon_days"], 5)
        self.assertAlmostEqual(scored["ranking_score"], -0.1360, places=3)

    def test_small_one_way_move_is_not_pinned(self):
        start = 1660.5
        prices = [1664.4 + i for i in range(10)]
        future = pd.DataFrame({"close_Price": prices})
        scored = score_forecast_path(future, last_actual_price=start, prediction_config=_cfg())
        self.assertTrue(scored["path_monotonic"])
        self.assertFalse(scored["pinned_to_rail"])
        self.assertTrue(scored["ranking_eligible"])


class TestPathScoreFromHorizons(unittest.TestCase):
    def test_skips_pinned_90d_walk_and_prefers_ensemble(self):
        horizons = [
            {'prediction_horizon_days': 30, 'predicted_price': 250.0, 'current_price': 242.67, 'model_type': 'rf'},
            {'prediction_horizon_days': 60, 'predicted_price': 270.0, 'current_price': 242.67, 'model_type': 'rf'},
            {'prediction_horizon_days': 90, 'predicted_price': 400.0, 'current_price': 242.67, 'model_type': 'rf'},
            {'prediction_horizon_days': 30, 'predicted_price': 256.0, 'current_price': 242.67, 'model_type': 'ensemble'},
            {'prediction_horizon_days': 60, 'predicted_price': 278.0, 'current_price': 242.67, 'model_type': 'ensemble'},
            {'prediction_horizon_days': 90, 'predicted_price': 303.3375, 'current_price': 242.67, 'model_type': 'ensemble'},
        ]
        scored = path_score_from_horizons(horizons, current_price=242.67, prediction_config=_cfg())
        self.assertTrue(scored["pinned_to_rail"])
        self.assertFalse(scored["ranking_eligible"])
        self.assertEqual(scored["path_shape"], "pinned_up")
        self.assertEqual(scored["forecast_return_pct"], 25.0)

    def test_interior_90d_is_eligible(self):
        horizons = [
            {'prediction_horizon_days': 30, 'predicted_price': 1675.0, 'current_price': 1660.5, 'model_type': 'ensemble'},
            {'prediction_horizon_days': 60, 'predicted_price': 1710.0, 'current_price': 1660.5, 'model_type': 'ensemble'},
            {'prediction_horizon_days': 90, 'predicted_price': 1768.16, 'current_price': 1660.5, 'model_type': 'ensemble'},
        ]
        scored = path_score_from_horizons(horizons, current_price=1660.5, prediction_config=_cfg())
        self.assertTrue(scored["ranking_eligible"])
        self.assertFalse(scored["pinned_to_rail"])
        self.assertEqual(scored["short_horizon_days"], 30)
        self.assertGreater(scored["ranking_score"], 0)


if __name__ == "__main__":
    unittest.main()
