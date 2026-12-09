"""Unit tests for gui_data.py data quality blacklist filtering."""

import os
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import gui_data


class TestGuiDataQualityBlacklistFiltering(unittest.TestCase):
    """Verify blacklisted/delisted symbols are excluded from active Data Quality alerts."""

    @patch("gui_data._load_active_blacklist", return_value={"AVB", "PHNX.L"})
    @patch("gui_data.pd.read_sql")
    def test_run_data_quality_queries_excludes_blacklisted_tickers(
        self,
        mock_read_sql,
        _mock_blacklist,
    ):
        def fake_read_sql(query, _engine):
            sql = str(query)
            if "FROM stock_info_data WHERE industry != 'Index'" in sql:
                return pd.DataFrame({"cnt": [790]})
            if "HAVING days_stale > 7" in sql:
                return pd.DataFrame(
                    {
                        "ticker": ["AVB", "PHNX.L", "AAPL"],
                        "last_date": ["2026-08-14", "2026-04-24", "2026-11-10"],
                        "days_stale": [108, 220, 20],
                    }
                )
            if "SELECT COUNT(DISTINCT ticker) AS cnt FROM" in sql and "financial_date_used" not in sql:
                return pd.DataFrame({"cnt": [790]})
            if "HAVING pct_null_pe > 50" in sql:
                return pd.DataFrame(
                    {
                        "ticker": ["PHNX.L", "EDV.L"],
                        "total_rows": [500, 500],
                        "pct_null_pe": [100, 80],
                        "pct_null_pb": [0, 0],
                        "pct_null_ps": [0, 0],
                        "pct_null_pfcf": [0, 0],
                    }
                )
            if "ABS(p_e) > 10000" in sql:
                return pd.DataFrame({"cnt": [12]})
            if "LEFT JOIN (SELECT DISTINCT ticker FROM stock_income_stmt_quarterly)" in sql:
                return pd.DataFrame({"ticker": ["PHNX.L", "AVB", "VOD.L"]})
            if "WHERE financial_date_used IS NULL" in sql:
                return pd.DataFrame({"cnt": [2]})
            raise AssertionError(f"Unexpected query: {sql}")

        mock_read_sql.side_effect = fake_read_sql

        summary = gui_data._run_data_quality_queries(engine=object())

        self.assertEqual(summary["blacklisted_stale_count"], 2)
        self.assertEqual(summary["stale_tickers"]["ticker"].tolist(), ["AAPL"])
        self.assertEqual(summary["null_ratio_tickers"]["ticker"].tolist(), ["EDV.L"])
        self.assertEqual(summary["missing_quarterly"], ["VOD.L"])

    @patch("gui_data._load_active_blacklist", return_value={"AVB"})
    @patch("gui_data.pd.read_sql")
    def test_all_stale_blacklisted_leaves_zero_active_stale_tickers(
        self,
        mock_read_sql,
        _mock_blacklist,
    ):
        def fake_read_sql(query, _engine):
            sql = str(query)
            if "HAVING days_stale > 7" in sql:
                return pd.DataFrame(
                    {"ticker": ["AVB"], "last_date": ["2026-08-14"], "days_stale": [108]}
                )
            if "HAVING pct_null_pe > 50" in sql:
                return pd.DataFrame(columns=["ticker", "total_rows", "pct_null_pe", "pct_null_pb", "pct_null_ps", "pct_null_pfcf"])
            if "LEFT JOIN (SELECT DISTINCT ticker FROM stock_income_stmt_quarterly)" in sql:
                return pd.DataFrame(columns=["ticker"])
            return pd.DataFrame({"cnt": [1]})

        mock_read_sql.side_effect = fake_read_sql

        summary = gui_data._run_data_quality_queries(engine=object())

        self.assertTrue(summary["stale_tickers"].empty)
        self.assertEqual(summary["blacklisted_stale_count"], 1)


if __name__ == "__main__":
    unittest.main()
