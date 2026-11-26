"""Unit tests for model_cache_utils — no TensorFlow required.

These run in the `app` container. Tests that import `ml_builder` belong in
`test_ml_builder_units.py` and should be executed in `ml`.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import model_cache_utils


class TestSklearnCacheHelpers(unittest.TestCase):
    """Direct regression tests for sklearn cache helper normalization and serialization."""

    def test_serialize_xgboost_hyperparameters_returns_constructor_safe_payload(self):
        """XGBoost serialization should whitelist and coerce constructor params."""
        model = MagicMock()
        model.get_params.return_value = {
            'n_estimators': '250',
            'max_depth': '4',
            'learning_rate': '0.05',
            'subsample': '0.8',
            'colsample_bytree': '0.7',
            'min_child_weight': '3',
            'gamma': '0.1',
            'reg_alpha': '0.2',
            'reg_lambda': '0.3',
            'verbosity': 2,
        }

        serialized = model_cache_utils.serialize_xgboost_hyperparameters(model)

        self.assertEqual(serialized['n_estimators'], 250)
        self.assertEqual(serialized['max_depth'], 4)
        self.assertEqual(serialized['learning_rate'], 0.05)
        self.assertNotIn('verbosity', serialized)

    def test_serialize_ridge_hyperparameters_returns_constructor_safe_payload(self):
        """Ridge serialization should keep only alpha and solver in normalized form."""
        model = MagicMock()
        model.get_params.return_value = {
            'alpha': '2.5',
            'solver': 'SAG',
            'random_state': 42,
            'max_iter': 10000,
        }

        serialized = model_cache_utils.serialize_ridge_hyperparameters(model)

        self.assertEqual(serialized, {'alpha': 2.5, 'solver': 'sag'})

    def test_serialize_svr_hyperparameters_uses_wrapped_regressor_params(self):
        """SVR serialization should unwrap the fitted target-transform regressor."""
        model = MagicMock()
        model.regressor_.get_params.return_value = {
            'kernel': 'RBF',
            'C': '1.5',
            'gamma': '0.01',
            'epsilon': '0.1',
            'max_iter': 10000,
        }

        serialized = model_cache_utils.serialize_svr_hyperparameters(model)

        self.assertEqual(serialized, {'kernel': 'rbf', 'C': 1.5, 'gamma': 0.01, 'epsilon': 0.1})

    def test_normalize_random_forest_maps_deprecated_friedman_mse(self):
        """Cached friedman_mse is equivalent to squared_error and must be remapped."""
        normalized = model_cache_utils.normalize_random_forest_hyperparameters({
            'criterion': 'friedman_mse',
        })
        serialized = model_cache_utils.serialize_random_forest_hyperparameters({
            'criterion': 'Friedman_MSE',
        })
        model = model_cache_utils.build_cached_random_forest_model({
            'criterion': 'friedman_mse',
            'n_estimators': 10,
        })

        self.assertEqual(normalized['criterion'], 'squared_error')
        self.assertEqual(serialized['criterion'], 'squared_error')
        self.assertEqual(model.get_params()['criterion'], 'squared_error')

    def test_serialize_random_forest_hyperparameters_returns_constructor_safe_payload(self):
        """Saved RF cache payloads should reflect the fitted estimator configuration."""
        model = model_cache_utils.build_cached_random_forest_model({
            'n_estimators': 150,
            'bootstrap': False,
            'max_samples': 0.7,
            'max_features': '0.5',
        })

        serialized = model_cache_utils.serialize_random_forest_hyperparameters(model)

        self.assertEqual(serialized['n_estimators'], 150)
        self.assertFalse(serialized['bootstrap'])
        self.assertIsNone(serialized['max_samples'])
        self.assertEqual(serialized['max_features'], 0.5)
