"""Unit tests for ml_scheduler.py automated data refresh -> train -> predict cycles."""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import ml_scheduler


class TestMLScheduler(unittest.TestCase):
    """Focused tests for Phase 1/3 data refresh integration and cycle isolation."""

    def setUp(self):
        ml_scheduler._shutdown.clear()

    def tearDown(self):
        ml_scheduler._shutdown.clear()

    @patch("price_predictor.run_predictions", return_value={"predicted": 5})
    @patch("model_trainer.run_model_training", return_value={"trained": 2})
    @patch("ml_scheduler._run_data_refresh", return_value={"success": 10})
    def test_run_cycle_executes_data_refresh_then_train_then_predict(
        self,
        mock_refresh,
        mock_train,
        mock_predict,
    ):
        call_order = []
        mock_refresh.side_effect = lambda **kw: call_order.append(("refresh", kw)) or {"success": 10}
        mock_train.side_effect = lambda **kw: call_order.append(("train", kw)) or {"trained": 2}
        mock_predict.side_effect = lambda **kw: call_order.append(("predict", kw)) or {"predicted": 5}

        ml_scheduler.run_cycle(
            train_max_age_days=30,
            predict_max_age_days=1,
            max_stocks=25,
            data_refresh_enabled=True,
            data_refresh_workers=3,
            data_refresh_update_only=True,
        )

        self.assertEqual([step[0] for step in call_order], ["refresh", "train", "predict"])
        self.assertEqual(call_order[0][1], {"workers": 3, "update_only": True})
        self.assertEqual(call_order[1][1], {"max_model_age_days": 30, "max_stocks": 25})
        self.assertEqual(call_order[2][1], {"max_prediction_age_days": 1})

    @patch("price_predictor.run_predictions", return_value={"predicted": 5})
    @patch("model_trainer.run_model_training", return_value={"trained": 2})
    @patch("ml_scheduler._run_data_refresh")
    def test_run_cycle_skips_data_refresh_when_disabled(
        self,
        mock_refresh,
        mock_train,
        mock_predict,
    ):
        ml_scheduler.run_cycle(
            train_max_age_days=30,
            predict_max_age_days=1,
            max_stocks=10,
            data_refresh_enabled=False,
        )

        mock_refresh.assert_not_called()
        mock_train.assert_called_once()
        mock_predict.assert_called_once()

    @patch("price_predictor.run_predictions", return_value={"predicted": 5})
    @patch("model_trainer.run_model_training", return_value={"trained": 2})
    @patch("ml_scheduler._run_data_refresh", side_effect=RuntimeError("Yahoo outage"))
    def test_data_refresh_failure_does_not_block_ml_phases(
        self,
        mock_refresh,
        mock_train,
        mock_predict,
    ):
        ml_scheduler.run_cycle(
            train_max_age_days=30,
            predict_max_age_days=1,
            max_stocks=10,
            data_refresh_enabled=True,
        )

        mock_refresh.assert_called_once()
        mock_train.assert_called_once()
        mock_predict.assert_called_once()

    @patch("stock_orchestrator.StockDataOrchestrator")
    @patch("blacklist_manager.filter_blacklisted", side_effect=lambda tickers: [t for t in tickers if t != "DEAD"])
    @patch("db_interactions.import_ticker_list", return_value=["AAPL", "DEAD", "MSFT"])
    def test_run_data_refresh_update_only_includes_market_indices_and_filters_blacklist(
        self,
        _mock_import_tickers,
        _mock_filter,
        mock_orchestrator_cls,
    ):
        orchestrator = MagicMock()
        orchestrator.db_con = object()
        orchestrator.run.return_value = {"success": 10}
        mock_orchestrator_cls.return_value = orchestrator

        result = ml_scheduler._run_data_refresh(workers=3, update_only=True)

        self.assertEqual(result, {"success": 10})
        call_kwargs = orchestrator.run.call_args.kwargs
        self.assertIn("AAPL", call_kwargs["tickers"])
        self.assertIn("MSFT", call_kwargs["tickers"])
        self.assertNotIn("DEAD", call_kwargs["tickers"])
        self.assertIn("^VIX", call_kwargs["tickers"])
        self.assertIn("^GSPC", call_kwargs["tickers"])
        self.assertFalse(call_kwargs["force_full"])
        self.assertTrue(call_kwargs["parallel"])
        self.assertEqual(call_kwargs["max_workers"], 3)
        self.assertTrue(call_kwargs["retry_stale"])

    @patch("stock_orchestrator.StockDataOrchestrator")
    @patch("db_interactions.import_ticker_list", return_value=[])
    def test_run_data_refresh_falls_back_to_index_discovery_when_db_empty(
        self,
        _mock_import_tickers,
        mock_orchestrator_cls,
    ):
        orchestrator = MagicMock()
        orchestrator.db_con = object()
        orchestrator.run.return_value = {"success": 500}
        mock_orchestrator_cls.return_value = orchestrator

        ml_scheduler._run_data_refresh(workers=1, update_only=True)

        call_kwargs = orchestrator.run.call_args.kwargs
        self.assertIsNone(call_kwargs["tickers"])
        self.assertFalse(call_kwargs["parallel"])
        self.assertEqual(call_kwargs["max_workers"], 1)
        self.assertIsNone(call_kwargs["retry_stale"])

    @patch("stock_orchestrator.StockDataOrchestrator")
    def test_run_data_refresh_raises_when_db_unavailable(self, mock_orchestrator_cls):
        orchestrator = MagicMock()
        orchestrator.db_con = None
        mock_orchestrator_cls.return_value = orchestrator

        with self.assertRaises(RuntimeError):
            ml_scheduler._run_data_refresh(workers=2, update_only=True)


if __name__ == "__main__":
    unittest.main()
