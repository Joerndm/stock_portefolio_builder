"""Ranking skips names pinned to a forecast rail."""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from portfolio_config import InvestmentStrategy, RiskLevel
import portfolio_builder


def _summary(ticker, current, prices, pinned=False):
    horizons = [
        {
            "prediction_horizon_days": days,
            "predicted_price": price,
            "current_price": current,
            "predicted_return": price / current - 1.0,
            "model_type": "ensemble",
            "prediction_std": 0.01,
            "confidence_lower_5": current * 0.95,
            "confidence_upper_95": current * 1.05,
        }
        for days, price in prices
    ]
    path_score = {
        "pinned_to_rail": pinned,
        "ranking_eligible": not pinned,
        "path_shape": "pinned_up" if pinned else "two_way",
        "forecast_return_pct": round((prices[-1][1] / current - 1.0) * 100.0, 2),
        "short_horizon_return_pct": round((prices[0][1] / current - 1.0) * 100.0, 4),
        "ranking_score": 0.2 if not pinned else 0.5,
    }
    return {
        "prediction_date": "2026-09-06",
        "current_price": current,
        "horizons": horizons,
        "path_score": path_score,
    }


class TestRankSkipsPinnedRails(unittest.TestCase):
    @patch("portfolio_builder._get_fundamental_score", return_value=0.0)
    @patch("portfolio_builder.db_interactions.get_prediction_summary")
    def test_pinned_names_are_dropped(self, mock_summary, _mock_fund):
        summaries = {
            "AMZN": _summary("AMZN", 242.67, [(30, 256.0), (90, 303.34)], pinned=True),
            "DSV.CO": _summary("DSV.CO", 1660.5, [(30, 1675.0), (90, 1768.16)], pinned=False),
            "ASML.AS": _summary("ASML.AS", 1634.4, [(30, 1610.0), (90, 1611.1)], pinned=False),
        }
        mock_summary.side_effect = lambda ticker, max_age_days=7: summaries.get(ticker)

        selected = portfolio_builder.rank_and_select_stocks(
            ["AMZN", "DSV.CO", "ASML.AS"],
            portfolio_size=10,
            risk_level=RiskLevel.MEDIUM,
            strategy=InvestmentStrategy.BALANCED,
        )
        self.assertEqual(selected, ["DSV.CO", "ASML.AS"])
        self.assertNotIn("AMZN", selected)


if __name__ == "__main__":
    unittest.main()
