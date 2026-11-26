"""Shared preprocessing contract for model training and prediction.

Pipeline steps (in order):
  1. Clean stock history (null handling, forward/back fill)
  2. Optional data-contract validation (``data_contracts``)
  3. Time-aware train/val/test split + scaling
  4. Optional correlation filter (train-only column decisions)
  5. Optional outlier removal (train rows only)
  6. Feature selection

Correlation and outlier steps are controlled by thresholds from
``pipeline_config.DataPipelineConfig``:
  - ``correlation_threshold`` <= 0 disables correlation filtering
  - ``outlier_zscore_threshold`` <= 0 disables outlier removal
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import numpy as np
import pandas as pd

import dimension_reduction
import split_dataset
from data_contracts import (
    FEATURE_SELECTION_OUTPUT_SCHEMA,
    ML_INPUT_SCHEMA,
    validate_dataframe,
)
from data_preprocessing import remove_correlated_features, remove_outliers

logger = logging.getLogger(__name__)


class InsufficientDataError(ValueError):
    """Raised when cleaned stock history is too short for the configured pipeline."""


@dataclass
class PreparedModelingData:
    """Prepared data contract shared by model_trainer and price_predictor."""

    stock_data_df: pd.DataFrame
    scaler_x: Any
    scaler_y: Any
    x_training_dataset_df: pd.DataFrame
    x_val_dataset_df: pd.DataFrame
    x_test_dataset_df: pd.DataFrame
    x_prediction_dataset_df: pd.DataFrame
    selected_features_model: Any
    selected_features_list: list[str]
    y_train_scaled: np.ndarray
    y_val_scaled: np.ndarray
    y_test_scaled: np.ndarray
    y_train_unscaled: np.ndarray
    y_val_unscaled: np.ndarray
    y_test_unscaled: np.ndarray
    rows_before_cleaning: int
    rows_after_cleaning: int
    min_rows_required: int
    dropped_correlated_features: list[str]
    train_outliers_removed: int

    @property
    def dropped_rows(self) -> int:
        return self.rows_before_cleaning - self.rows_after_cleaning


def required_min_rows(time_steps: int, min_rows_floor: int) -> int:
    """Return the shared minimum row requirement for training and prediction."""
    return max(min_rows_floor, time_steps + 50)


def recommended_feature_count(
    train_sample_count: int,
    available_feature_count: int,
    min_samples_per_feature: int = 10,
) -> int:
    """Cap selected features so the training split keeps a minimum sample/feature ratio."""
    if available_feature_count <= 0:
        return 0

    max_feature_count = max(1, train_sample_count // max(min_samples_per_feature, 1))
    return min(available_feature_count, max_feature_count)


def _clean_stock_dataset(stock_data_df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    cleaned_df = stock_data_df.copy()
    cleaned_df["date"] = pd.to_datetime(cleaned_df["date"])
    rows_before_cleaning = len(cleaned_df)

    cleaned_df = cleaned_df.dropna(axis=1, how="all")

    always_required = [
        "date",
        "ticker",
        "close_Price",
        "open_Price",
        "high_Price",
        "low_Price",
    ]
    critical_cols = [column for column in always_required if column in cleaned_df.columns]
    cleaned_df = cleaned_df.dropna(subset=critical_cols)

    feature_cols = [column for column in cleaned_df.columns if column not in ("date", "ticker")]
    if feature_cols:
        cleaned_df.loc[:, feature_cols] = cleaned_df[feature_cols].ffill().bfill()

    cleaned_df = cleaned_df.dropna(axis=0, how="any")
    cleaned_df = cleaned_df.dropna(axis=1, how="any")

    rows_after_cleaning = len(cleaned_df)
    return cleaned_df, rows_before_cleaning, rows_after_cleaning


def _apply_correlation_filter(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    x_pred: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Drop highly correlated columns decided from the *training* split only."""
    if threshold is None or threshold <= 0:
        return x_train, x_val, x_test, x_pred, []

    _, dropped = remove_correlated_features(x_train, threshold=threshold)
    if not dropped:
        return x_train, x_val, x_test, x_pred, []

    # Only drop columns that exist in all frames
    dropped = [c for c in dropped if c in x_train.columns]
    if not dropped:
        return x_train, x_val, x_test, x_pred, []

    logger.info(
        "Correlation filter (threshold=%.2f): dropping %d train-decided columns",
        threshold,
        len(dropped),
    )
    return (
        x_train.drop(columns=dropped, errors="ignore"),
        x_val.drop(columns=dropped, errors="ignore"),
        x_test.drop(columns=dropped, errors="ignore"),
        x_pred.drop(columns=dropped, errors="ignore"),
        dropped,
    )


def _apply_train_outlier_removal(
    x_train: pd.DataFrame,
    y_train_unscaled: np.ndarray,
    y_train_scaled: np.ndarray,
    threshold: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Remove outlier *training* rows only (val/test untouched)."""
    if threshold is None or threshold <= 0:
        return x_train, y_train_unscaled, y_train_scaled, 0

    x_vals = x_train.values
    y_vals = np.asarray(y_train_unscaled).reshape(-1)
    if len(x_vals) != len(y_vals):
        logger.warning(
            "Outlier removal skipped: x/y length mismatch (%d vs %d)",
            len(x_vals),
            len(y_vals),
        )
        return x_train, y_train_unscaled, y_train_scaled, 0

    x_clean, y_clean = remove_outliers(x_vals, y_vals, threshold=threshold)
    removed = len(x_vals) - len(x_clean)
    if removed <= 0:
        return x_train, y_train_unscaled, y_train_scaled, 0

    # Rebuild scaled y with the same row mask
    # remove_outliers uses z-score mask; recompute mask for scaled y alignment
    from scipy.stats import zscore

    z = np.abs(zscore(x_vals, axis=0, nan_policy="omit"))
    z = np.nan_to_num(z, nan=0.0)
    mask = (z < threshold).all(axis=1)
    y_scaled_clean = np.asarray(y_train_scaled).reshape(-1)[mask]

    x_train_clean = pd.DataFrame(x_clean, columns=list(x_train.columns))
    logger.info(
        "Outlier removal (z>%.1f): dropped %d / %d training rows",
        threshold,
        removed,
        len(x_vals),
    )
    return x_train_clean, y_clean, y_scaled_clean, int(removed)


def prepare_modeling_data(
    stock_data_df: pd.DataFrame,
    *,
    time_steps: int,
    validation_size: float,
    test_size: float,
    min_rows_floor: int,
    correlation_threshold: float = 0.0,
    outlier_zscore_threshold: float = 0.0,
    validate_contracts: bool = True,
    dataset_splitter: Callable[..., tuple[Any, ...]] = split_dataset.dataset_train_test_split,
    feature_selector: Callable[..., tuple[Any, ...]] = dimension_reduction.feature_selection_rf,
) -> PreparedModelingData:
    """Clean, split, scale, optionally filter, and reduce features for both pipeline phases.

    Parameters
    ----------
    correlation_threshold :
        Absolute Pearson threshold for train-only column dropping. ``<= 0`` disables.
    outlier_zscore_threshold :
        Z-score cutoff for train-row removal. ``<= 0`` disables.
    validate_contracts :
        When True, run ``data_contracts.validate_dataframe`` at key boundaries
        (warnings only — does not hard-fail unless schema min_rows is violated
        after cleaning, which is already covered by ``InsufficientDataError``).
    """
    cleaned_df, rows_before_cleaning, rows_after_cleaning = _clean_stock_dataset(stock_data_df)
    min_rows_required = required_min_rows(time_steps, min_rows_floor)

    if len(cleaned_df) < min_rows_required:
        raise InsufficientDataError(
            f"Insufficient data: {len(cleaned_df)} rows after cleaning "
            f"(need >= {min_rows_required} for time_steps={time_steps})"
        )

    if validate_contracts:
        contract_errors = validate_dataframe(
            cleaned_df,
            ML_INPUT_SCHEMA,
            context="prepare_modeling_data/cleaned",
            raise_on_error=False,
        )
        for err in contract_errors:
            logger.warning("Data contract: %s", err)

    scaler_x, scaler_y, x_train_scaled, x_val_scaled, x_test_scaled, \
        y_train_scaled, y_val_scaled, y_test_scaled, x_predictions = dataset_splitter(
            cleaned_df,
            test_size,
            validation_size=validation_size,
        )

    y_train_unscaled = scaler_y.inverse_transform(
        np.asarray(y_train_scaled).reshape(-1, 1)
    ).flatten()
    y_val_unscaled = scaler_y.inverse_transform(
        np.asarray(y_val_scaled).reshape(-1, 1)
    ).flatten()
    y_test_unscaled = scaler_y.inverse_transform(
        np.asarray(y_test_scaled).reshape(-1, 1)
    ).flatten()

    x_training_data = pd.DataFrame(x_train_scaled)
    x_val_data = pd.DataFrame(x_val_scaled)
    x_test_data = pd.DataFrame(x_test_scaled)
    y_training_data_df = pd.Series(y_train_unscaled)
    y_val_data_df = pd.Series(y_val_unscaled)
    y_test_data_df = pd.Series(y_test_unscaled)
    prediction_data = pd.DataFrame(x_predictions)

    # ── Optional correlation filter (train decides columns) ──
    x_training_data, x_val_data, x_test_data, prediction_data, dropped_corr = (
        _apply_correlation_filter(
            x_training_data,
            x_val_data,
            x_test_data,
            prediction_data,
            threshold=correlation_threshold,
        )
    )

    # ── Optional outlier removal (train rows only) ──
    x_training_data, y_train_unscaled, y_train_scaled, outliers_removed = (
        _apply_train_outlier_removal(
            x_training_data,
            y_train_unscaled,
            y_train_scaled,
            threshold=outlier_zscore_threshold,
        )
    )
    y_training_data_df = pd.Series(y_train_unscaled)

    feature_amount = recommended_feature_count(
        train_sample_count=len(x_training_data),
        available_feature_count=len(x_training_data.columns),
    )

    x_training_dataset, x_val_dataset, x_test_dataset, x_prediction_dataset, \
        selected_features_model, selected_features_list = feature_selector(
            feature_amount,
            x_training_data,
            x_val_data,
            x_test_data,
            y_training_data_df,
            y_val_data_df,
            y_test_data_df,
            prediction_data,
            cleaned_df,
        )

    x_training_dataset_df = pd.DataFrame(x_training_dataset, columns=selected_features_list)
    x_val_dataset_df = pd.DataFrame(x_val_dataset, columns=selected_features_list)
    x_test_dataset_df = pd.DataFrame(x_test_dataset, columns=selected_features_list)
    x_prediction_dataset_df = pd.DataFrame(x_prediction_dataset, columns=selected_features_list)

    if validate_contracts:
        for label, frame in (
            ("train", x_training_dataset_df),
            ("val", x_val_dataset_df),
            ("test", x_test_dataset_df),
        ):
            errs = validate_dataframe(
                frame,
                FEATURE_SELECTION_OUTPUT_SCHEMA,
                context=f"prepare_modeling_data/{label}",
                raise_on_error=False,
            )
            for err in errs:
                logger.warning("Data contract: %s", err)

    return PreparedModelingData(
        stock_data_df=cleaned_df,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        x_training_dataset_df=x_training_dataset_df,
        x_val_dataset_df=x_val_dataset_df,
        x_test_dataset_df=x_test_dataset_df,
        x_prediction_dataset_df=x_prediction_dataset_df,
        selected_features_model=selected_features_model,
        selected_features_list=list(selected_features_list),
        y_train_scaled=np.asarray(y_train_scaled),
        y_val_scaled=np.asarray(y_val_scaled),
        y_test_scaled=np.asarray(y_test_scaled),
        y_train_unscaled=np.asarray(y_train_unscaled),
        y_val_unscaled=np.asarray(y_val_unscaled),
        y_test_unscaled=np.asarray(y_test_unscaled),
        rows_before_cleaning=rows_before_cleaning,
        rows_after_cleaning=rows_after_cleaning,
        min_rows_required=min_rows_required,
        dropped_correlated_features=list(dropped_corr),
        train_outliers_removed=int(outliers_removed),
    )
