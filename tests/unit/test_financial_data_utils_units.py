"""Unit tests for financial_data_utils.py."""

import os
import sys
import unittest

import pandas as pd


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from financial_data_utils import (
    calculate_available_annual_ratios,
    drop_all_null_columns,
    ensure_current_liabilities_column,
    ensure_total_liabilities_column,
    populate_quarterly_per_share_metrics,
)


class TestFinancialDataUtils(unittest.TestCase):
    """Focused regression coverage for financial data normalization helpers."""

    def test_drop_all_null_columns_keeps_partially_populated_financial_fields(self):
        dataframe = pd.DataFrame(
            {
                "average_shares": [1000.0, None],
                "revenue": [500.0, 550.0],
                "all_null_metric": [None, None],
            }
        )

        result = drop_all_null_columns(dataframe)

        self.assertIn("average_shares", result.columns)
        self.assertIn("revenue", result.columns)
        self.assertNotIn("all_null_metric", result.columns)

    def test_ensure_current_liabilities_column_adds_zero_fallback(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31")],
                "Current Assets": [125.0],
            }
        )

        result = ensure_current_liabilities_column(balancesheet_df)

        self.assertIn("Current Liabilities", result.columns)
        self.assertEqual(result.loc[0, "Current Liabilities"], 0.0)

    def test_ensure_current_liabilities_column_renames_derivative_liabilities(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31")],
                "Derivative Product Liabilities": [42.0],
            }
        )

        result = ensure_current_liabilities_column(balancesheet_df)

        self.assertIn("Current Liabilities", result.columns)
        self.assertNotIn("Derivative Product Liabilities", result.columns)
        self.assertEqual(result.loc[0, "Current Liabilities"], 42.0)

    def test_ensure_current_liabilities_column_populates_cash_aliases(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31")],
                "Cash And Cash Equivalents": [17.5],
            }
        )

        result = ensure_current_liabilities_column(balancesheet_df)

        self.assertEqual(result.loc[0, "Cash And Cash Equivalents"], 17.5)
        self.assertEqual(
            result.loc[0, "Cash Cash Equivalents And Short Term Investments"],
            17.5,
        )

    def test_ensure_total_liabilities_derives_from_current_and_non_current(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")],
                "Current Liabilities": [102_745.0, 89_122.0],
                "Total Non Current Liabilities Net Minority Interest": [77_271.0, 36_050.0],
            }
        )

        result = ensure_total_liabilities_column(balancesheet_df)

        self.assertIn("Total Liabilities Net Minority Interest", result.columns)
        self.assertAlmostEqual(result.loc[0, "Total Liabilities Net Minority Interest"], 180_016.0)
        self.assertAlmostEqual(result.loc[1, "Total Liabilities Net Minority Interest"], 125_172.0)

    def test_ensure_total_liabilities_falls_back_to_assets_minus_equity(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")],
                "Total Assets": [206_803.0, 111_601.0],
                "Total Equity Gross Minority Interest": [157_293.0, 79_327.0],
            }
        )

        result = ensure_total_liabilities_column(balancesheet_df)

        self.assertAlmostEqual(result.loc[0, "Total Liabilities Net Minority Interest"], 49_510.0)
        self.assertAlmostEqual(result.loc[1, "Total Liabilities Net Minority Interest"], 32_274.0)

    def test_ensure_total_liabilities_preserves_reported_values_and_fills_nulls(self):
        balancesheet_df = pd.DataFrame(
            {
                "Date": [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")],
                "Total Liabilities Net Minority Interest": [292_455.0, None],
                "Total Assets": [404_548.0, 359_241.0],
                "Stockholders Equity": [112_093.0, 73_733.0],
            }
        )

        result = ensure_total_liabilities_column(balancesheet_df)

        self.assertAlmostEqual(result.loc[0, "Total Liabilities Net Minority Interest"], 292_455.0)
        self.assertAlmostEqual(result.loc[1, "Total Liabilities Net Minority Interest"], 285_508.0)

    def test_populate_quarterly_per_share_metrics_fills_ttm_and_preserves_order(self):
        income_df = pd.DataFrame(
            {
                "fiscal_quarter_end": [
                    pd.Timestamp("2026-09-30").date(),
                    pd.Timestamp("2026-06-30").date(),
                    pd.Timestamp("2026-03-31").date(),
                ],
                "shares_diluted": [None, 100.0, 110.0],
                "net_income_ttm": [500.0, 400.0, 330.0],
                "eps_diluted_ttm": [None, 4.25, None],
            }
        )
        bs_df = pd.DataFrame(
            {
                "fiscal_quarter_end": [
                    pd.Timestamp("2026-09-30").date(),
                    pd.Timestamp("2026-06-30").date(),
                    pd.Timestamp("2025-12-31").date(),
                ],
                "total_equity": [1000.0, 900.0, 880.0],
                "book_value_per_share": [None, None, None],
            }
        )
        cf_df = pd.DataFrame(
            {
                "fiscal_quarter_end": [
                    pd.Timestamp("2026-09-30").date(),
                    pd.Timestamp("2026-06-30").date(),
                ],
                "free_cash_flow_ttm": [600.0, 500.0],
                "operating_cash_flow_ttm": [700.0, 600.0],
                "fcf_per_share_ttm": [None, None],
            }
        )

        inc_out, bs_out, cf_out = populate_quarterly_per_share_metrics(income_df, bs_df, cf_df)

        # Row order remains DESC as passed in; latest quarter inherits 100.0 shares via ffill
        self.assertEqual(inc_out.loc[0, "fiscal_quarter_end"], pd.Timestamp("2026-09-30").date())
        self.assertAlmostEqual(inc_out.loc[0, "eps_diluted_ttm"], 5.0)
        # Existing reported eps_diluted_ttm is preserved
        self.assertAlmostEqual(inc_out.loc[1, "eps_diluted_ttm"], 4.25)
        self.assertAlmostEqual(inc_out.loc[2, "eps_diluted_ttm"], 3.0)

        # Balance sheet BVPS uses matched/ffilled/earliest shares cleanly
        self.assertAlmostEqual(bs_out.loc[0, "book_value_per_share"], 10.0)
        self.assertAlmostEqual(bs_out.loc[1, "book_value_per_share"], 9.0)
        self.assertAlmostEqual(bs_out.loc[2, "book_value_per_share"], 8.0)

        # Cash flow FCF & OCF per share derived cleanly
        self.assertAlmostEqual(cf_out.loc[0, "fcf_per_share_ttm"], 6.0)
        self.assertAlmostEqual(cf_out.loc[1, "fcf_per_share_ttm"], 5.0)
        self.assertAlmostEqual(cf_out.loc[0, "ocf_per_share_ttm"], 7.0)

    def test_calculate_available_annual_ratios_keeps_partial_ratio_coverage(self):
        dataframe = pd.DataFrame(
            {
                "close_Price": [100.0, 110.0],
                "revenue": [500.0, 550.0],
                "average_shares": [10.0, 10.0],
                "eps": [5.0, 5.5],
                "book_Value_Per_Share": [50.0, 55.0],
            }
        )

        result = calculate_available_annual_ratios(dataframe)

        self.assertTrue(pd.isna(result.loc[0, "P/S"]))
        self.assertAlmostEqual(result.loc[1, "P/S"], 2.0)
        self.assertAlmostEqual(result.loc[1, "P/E"], 20.0)
        self.assertAlmostEqual(result.loc[1, "P/B"], 2.0)
        self.assertTrue(pd.isna(result.loc[1, "P/FCF"]))


if __name__ == "__main__":
    unittest.main()