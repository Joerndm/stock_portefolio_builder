"""Unit tests for hyperparameter cache error hardening.

Ensures save/load failures are not silent and surface schema/ENUM guidance
for ridge/svr model types.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import db_interactions


class TestHyperparameterStorageErrors(unittest.TestCase):
    def test_valid_model_types_include_ridge_and_svr(self):
        self.assertIn("ridge", db_interactions.VALID_MODEL_TYPES)
        self.assertIn("svr", db_interactions.VALID_MODEL_TYPES)

    def test_save_rejects_unknown_model_type(self):
        with self.assertRaises(ValueError):
            db_interactions.save_hyperparameters(
                ticker="AAPL",
                model_type="not_a_model",
                hyperparameters={"alpha": 1.0},
            )

    @patch("db_interactions.db_connectors.pandas_mysql_connector")
    @patch("db_interactions.fetch_secrets.secret_import")
    def test_save_raises_storage_error_on_db_failure(self, mock_secrets, mock_connector):
        mock_secrets.return_value = ("h", "u", "p", "db")
        conn = MagicMock()
        conn.begin.return_value.__enter__.return_value.execute.side_effect = Exception(
            "Data truncated for column 'model_type' at row 1"
        )
        mock_connector.return_value = conn

        with self.assertRaises(db_interactions.HyperparameterStorageError) as ctx:
            db_interactions.save_hyperparameters(
                ticker="BNP.PA",
                model_type="ridge",
                hyperparameters={"alpha": 1.0},
            )

        message = str(ctx.exception)
        self.assertIn("ridge", message.lower())
        self.assertIn("ENUM", message)
        self.assertIn("ALTER TABLE model_hyperparameters", message)

    @patch("db_interactions.db_connectors.pandas_mysql_connector")
    @patch("db_interactions.fetch_secrets.secret_import")
    def test_save_success_returns_true(self, mock_secrets, mock_connector):
        mock_secrets.return_value = ("h", "u", "p", "db")
        conn = MagicMock()
        mock_connector.return_value = conn

        ok = db_interactions.save_hyperparameters(
            ticker="AAPL",
            model_type="rf",
            hyperparameters={"n_estimators": 100},
        )
        self.assertTrue(ok)

    @patch("db_interactions.pd.read_sql", return_value=__import__("pandas").DataFrame())
    @patch("db_interactions.db_connectors.pandas_mysql_connector")
    @patch("db_interactions.fetch_secrets.secret_import")
    def test_load_empty_cache_returns_none(self, mock_secrets, mock_connector, _mock_sql):
        mock_secrets.return_value = ("h", "u", "p", "db")
        mock_connector.return_value = MagicMock()
        result = db_interactions.load_hyperparameters("AAPL", "ridge")
        self.assertIsNone(result)

    @patch("db_interactions.db_connectors.pandas_mysql_connector")
    @patch("db_interactions.fetch_secrets.secret_import")
    def test_load_raises_on_connection_failure(self, mock_secrets, mock_connector):
        mock_secrets.return_value = ("h", "u", "p", "db")
        mock_connector.side_effect = Exception("connection refused")

        with self.assertRaises(db_interactions.HyperparameterStorageError):
            db_interactions.load_hyperparameters("AAPL", "rf")


class TestCreateSklearnTuner(unittest.TestCase):
    def test_create_sklearn_tuner_defined_in_source(self):
        """App-container safe: do not import TensorFlow just to prove the helper exists."""
        here = Path(__file__).resolve()
        source = None
        for parent in here.parents:
            candidate = parent / "ml_builder.py"
            if candidate.is_file():
                source = candidate
                break
        self.assertIsNotNone(source, f"ml_builder.py not found walking up from {here}")
        text = source.read_text(encoding="utf-8")
        self.assertIn(
            "def create_sklearn_tuner(",
            text,
            msg=(
                f"{source} does not define create_sklearn_tuner. "
                "Copy the updated ml_builder.py into the repo root mounted at /app "
                "(not only this test file), then re-run pytest."
            ),
        )


if __name__ == "__main__":
    unittest.main()
