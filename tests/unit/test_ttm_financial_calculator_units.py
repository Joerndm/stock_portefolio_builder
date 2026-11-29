"""Unit tests for TTMFinancialCalculator annual statement alignment."""

import os
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from ttm_financial_calculator import TTMFinancialCalculator


class TestAnnualRatioStatementAlignment(unittest.TestCase):
    """Regression tests for mismatched annual income/balance-sheet/cash-flow lengths."""

    @patch("ttm_financial_calculator.yf.Ticker")
    def test_mismatched_statement_lengths_align_by_date_without_error(self, mock_ticker):
        mock_ticker.return_value.info = {"sharesOutstanding": 100.0}

        income_dates = pd.to_datetime(
            ["2021-12-31", "2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
        )
        bs_dates = pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"])
        cf_dates = pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"])

        income_df = pd.DataFrame(
            {
                "Diluted Average Shares": [100.0] * 5,
                "Net Income Common Stockholders": [200.0, 250.0, 300.0, 400.0, 500.0],
                "Total Revenue": [1000.0, 1100.0, 1200.0, 1400.0, 1500.0],
            },
            index=income_dates,
        )
        # Reversed order + fewer years (4 vs 5) to verify alignment by fiscal date, not position
        bs_df = pd.DataFrame(
            {"Stockholders Equity": [2000.0, 1600.0, 1200.0, 1000.0]},
            index=bs_dates[::-1],
        )
        cf_df = pd.DataFrame(
            {"Free Cash Flow": [450.0, 350.0, 250.0]},
            index=cf_dates[::-1],
        )

        price_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2022-06-01", "2022-06-02", "2025-06-01", "2025-06-02"]),
                "close_Price": [20.0, 20.0, 80.0, 80.0],
            }
        )

        calc = TTMFinancialCalculator()
        result = calc._calculate_ratios_from_annual(
            "BARC.L",
            price_df,
            {
                "income_data": income_df,
                "balance_sheet": bs_df,
                "cash_flow": cf_df,
                "quarters_available": 0,
            },
        )

        # Row 0 is shifted to NaN (1-day look-ahead shift)
        self.assertTrue(pd.isna(result.loc[0, "P/E"]))

        # Row 1 uses 2021-12-31 financials: EPS=2.0 -> P/E=10.0; no 2021 BS/CF -> P/B & P/FCF NaN
        self.assertAlmostEqual(result.loc[1, "P/E"], 10.0)
        self.assertAlmostEqual(result.loc[1, "P/S"], 2.0)
        self.assertTrue(pd.isna(result.loc[1, "P/B"]))
        self.assertTrue(pd.isna(result.loc[1, "P/FCF"]))

        # Row 3 uses 2024-12-31 financials: EPS=4.0, BVPS=16.0, Rev/sh=14.0, FCF/sh=3.5
        self.assertAlmostEqual(result.loc[3, "P/E"], 80.0 / 4.0)
        self.assertAlmostEqual(result.loc[3, "P/B"], 80.0 / 16.0)
        self.assertAlmostEqual(result.loc[3, "P/S"], 80.0 / 14.0)
        self.assertAlmostEqual(result.loc[3, "P/FCF"], 80.0 / 3.5)


if __name__ == "__main__":
    unittest.main()
