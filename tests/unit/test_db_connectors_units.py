"""Unit tests for SQLAlchemy engine caching in db_connectors."""

import unittest
from unittest.mock import MagicMock, patch

import db_connectors


class TestDbConnectors(unittest.TestCase):
    def setUp(self):
        db_connectors.dispose_cached_engines()

    def tearDown(self):
        db_connectors.dispose_cached_engines()

    @patch("db_connectors.create_engine")
    def test_pandas_mysql_connector_reuses_engine_for_same_credentials(self, mock_create_engine):
        fake_engine = MagicMock(name="engine_1")
        mock_create_engine.return_value = fake_engine

        first = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_a")
        second = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_a")

        self.assertIs(first, fake_engine)
        self.assertIs(second, fake_engine)
        mock_create_engine.assert_called_once()
        kwargs = mock_create_engine.call_args.kwargs
        self.assertEqual(kwargs["pool_size"], 10)
        self.assertEqual(kwargs["max_overflow"], 20)
        self.assertTrue(kwargs["pool_pre_ping"])
        self.assertEqual(kwargs["pool_recycle"], 3600)
        self.assertEqual(kwargs["pool_timeout"], 30)

    @patch("db_connectors.create_engine")
    def test_pandas_mysql_connector_separates_distinct_databases(self, mock_create_engine):
        engine_a = MagicMock(name="engine_a")
        engine_b = MagicMock(name="engine_b")
        mock_create_engine.side_effect = [engine_a, engine_b]

        first = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_a")
        second = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_b")

        self.assertIs(first, engine_a)
        self.assertIs(second, engine_b)
        self.assertEqual(mock_create_engine.call_count, 2)

    @patch("db_connectors.create_engine")
    def test_dispose_cached_engines_disposes_and_clears_cache(self, mock_create_engine):
        engine_1 = MagicMock(name="engine_1")
        engine_2 = MagicMock(name="engine_2")
        mock_create_engine.side_effect = [engine_1, engine_2]

        first = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_a")
        db_connectors.dispose_cached_engines()
        second = db_connectors.pandas_mysql_connector("localhost", "user", "pass", "db_a")

        self.assertIs(first, engine_1)
        engine_1.dispose.assert_called_once()
        self.assertIs(second, engine_2)
        self.assertEqual(mock_create_engine.call_count, 2)


if __name__ == "__main__":
    unittest.main()
