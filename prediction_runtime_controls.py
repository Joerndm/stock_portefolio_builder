"""Helpers for recursive forecast stabilization and cached history lookups."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd


RETURN_FEATURE_PERIODS = {
    "1M": (21, "1y"),
    "3M": (63, "1y"),
    "6M": (126, "1y"),
    "9M": (189, "1y"),
    "1Y": (252, "2y"),
    "2Y": (504, "3y"),
    "3Y": (756, "4y"),
    "4Y": (1008, "5y"),
    "5Y": (1260, "6y"),
}

# Price-level features that scale with the predicted close. Recalculating them
# on a recursive path creates a self-reinforcing drift (ASML 1634 → 11583).
# Freeze the last *actual* values for the future window; keep updating returns,
# RSI/MACD, and return-based volatility.
PRICE_LEVEL_FEATURES = frozenset({
    "sma_5", "sma_20", "sma_40", "sma_120", "sma_200",
    "ema_5", "ema_20", "ema_40", "ema_120", "ema_200",
    "std_Div_5", "std_Div_20", "std_Div_40", "std_Div_120", "std_Div_200",
    "bollinger_Band_5_2STD", "bollinger_Band_20_2STD", "bollinger_Band_40_2STD",
    "bollinger_Band_120_2STD", "bollinger_Band_200_2STD",
    "atr_14", "ATR_14", "vwap",
    "p_s", "p_e", "p_b", "p_fcf",
})


def historical_close_return_stats(close_prices) -> dict[str, float]:
    """Mean/std of close-to-close simple returns. Ignores a possibly-mis-scaled 1D column."""
    closes = pd.to_numeric(pd.Series(close_prices), errors="coerce").dropna()
    returns = closes.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if returns.empty:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    return {
        "mean": float(returns.mean()),
        "std": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "count": int(len(returns)),
    }


def snapshot_frozen_price_level_features(
    source_row,
    selected_features: Sequence[str] | None = None,
) -> dict[str, float]:
    """Capture last-actual values for price-level features that must not recurse."""
    if source_row is None:
        return {}
    if isinstance(source_row, pd.DataFrame):
        if source_row.empty:
            return {}
        source_row = source_row.iloc[-1]

    selected = set(selected_features) if selected_features is not None else None
    frozen: dict[str, float] = {}
    for feature in PRICE_LEVEL_FEATURES:
        if selected is not None and feature not in selected:
            continue
        if feature not in source_row.index:
            continue
        value = pd.to_numeric(source_row[feature], errors="coerce")
        if pd.isna(value):
            continue
        frozen[feature] = float(value)
    return frozen


def apply_frozen_price_level_features(future_df: pd.DataFrame, frozen_features: Mapping[str, float]) -> pd.DataFrame:
    """Overwrite price-level columns on the next forecast row with the frozen snapshot."""
    if future_df is None or future_df.empty or not frozen_features:
        return future_df
    for feature, value in frozen_features.items():
        future_df[feature] = value
    return future_df


def _almost_equal(left: float, right: float, rel: float = 1e-4) -> bool:
    scale = max(abs(left), abs(right), 1e-12)
    return abs(left - right) <= rel * scale


def score_forecast_path(
    future_df: pd.DataFrame,
    *,
    last_actual_price: float | None,
    prediction_config=None,
) -> dict[str, object]:
    """Score the future window for ranking; flag paths that sat on a cap rail.

    ``forecast_return_pct`` is kept as a diagnostic. Ranking should use
    ``ranking_score`` (mean daily return over the first ``short_horizon_days``)
    and skip names with ``pinned_to_rail``.
    """
    empty = {
        "short_horizon_days": 0,
        "short_horizon_return_pct": None,
        "short_horizon_mean_daily_pct": None,
        "path_monotonic": False,
        "path_shape": "unknown",
        "pinned_to_abs_cap": False,
        "pinned_to_rail": False,
        "ranking_eligible": False,
        "ranking_score": None,
    }
    if future_df is None or future_df.empty or "close_Price" not in future_df.columns:
        return empty

    prices = pd.to_numeric(future_df["close_Price"], errors="coerce").dropna()
    if prices.empty:
        return empty

    start = float(last_actual_price) if last_actual_price else float(prices.iloc[0])
    if start <= 0:
        return empty

    first = float(prices.iloc[0])
    last = float(prices.iloc[-1])
    low = float(prices.min())
    high = float(prices.max())
    horizon_return = last / start - 1.0
    forecast_return_pct = round(horizon_return * 100.0, 2)

    monotonic_up = _almost_equal(low, first) and _almost_equal(high, last)
    monotonic_down = _almost_equal(high, first) and _almost_equal(low, last)
    path_monotonic = bool(monotonic_up or monotonic_down)
    if monotonic_up:
        path_shape = "one_way_up"
    elif monotonic_down:
        path_shape = "one_way_down"
    else:
        path_shape = "two_way"

    max_horizon_return = float(getattr(prediction_config, "max_horizon_return", 0.25) or 0.25)
    rail_pin_return = float(getattr(prediction_config, "rail_pin_return", 0.20) or 0.20)
    pinned_to_abs_cap = abs(horizon_return) + 1e-6 >= max_horizon_return
    pinned_to_rail = bool(
        pinned_to_abs_cap or (path_monotonic and abs(horizon_return) + 1e-6 >= rail_pin_return)
    )
    if pinned_to_rail and monotonic_up:
        path_shape = "pinned_up"
    elif pinned_to_rail and monotonic_down:
        path_shape = "pinned_down"

    short_days = int(getattr(prediction_config, "short_horizon_days", 10) or 10)
    short_days = max(1, min(short_days, len(prices)))
    short_prices = prices.iloc[:short_days]
    short_horizon_return = float(short_prices.iloc[-1]) / start - 1.0

    if "1D" in future_df.columns:
        daily = pd.to_numeric(future_df["1D"].iloc[:short_days], errors="coerce").dropna()
    else:
        daily = pd.concat(
            [pd.Series([first / start - 1.0]), short_prices.pct_change().iloc[1:]],
            ignore_index=True,
        ).replace([np.inf, -np.inf], np.nan).dropna()
    mean_daily = float(daily.mean()) if len(daily) else 0.0

    return {
        "short_horizon_days": short_days,
        "short_horizon_return_pct": round(short_horizon_return * 100.0, 4),
        "short_horizon_mean_daily_pct": round(mean_daily * 100.0, 4),
        "path_monotonic": path_monotonic,
        "path_shape": path_shape,
        "pinned_to_abs_cap": pinned_to_abs_cap,
        "pinned_to_rail": pinned_to_rail,
        "ranking_eligible": not pinned_to_rail,
        "ranking_score": round(mean_daily * 100.0, 4),
        "forecast_return_pct": forecast_return_pct,
    }


def path_score_from_horizons(
    horizons: Sequence[Mapping],
    *,
    current_price: float | None,
    prediction_config=None,
) -> dict[str, object]:
    """Rebuild the ranking/pin flags from stored 30/60/90/252 snapshot rows.

    Portfolio construction only sees ``stock_prediction_extended``, not the
    prediction-log JSON. Prefer ``model_type=ensemble`` rows when both
    ensemble and per-model snapshots exist.
    """
    empty = score_forecast_path(pd.DataFrame(), last_actual_price=None)
    if not horizons:
        return empty

    records = [dict(row) for row in horizons]
    ensemble_rows = [
        row for row in records
        if str(row.get("model_type") or "ensemble").strip().lower() == "ensemble"
    ]
    chosen = ensemble_rows or records

    by_horizon: dict[int, Mapping] = {}
    for row in chosen:
        try:
            horizon = int(row.get("prediction_horizon_days"))
        except (TypeError, ValueError):
            continue
        if horizon <= 0:
            continue
        by_horizon[horizon] = row

    if not by_horizon:
        return empty

    start = current_price
    if not start:
        first = next(iter(by_horizon.values()))
        start = first.get("current_price")
    try:
        start = float(start)
    except (TypeError, ValueError):
        return empty
    if start <= 0:
        return empty

    ordered = sorted(by_horizon.items())
    prices = [start] + [float(row.get("predicted_price")) for _, row in ordered if row.get("predicted_price") is not None]
    if len(prices) < 2:
        return empty

    future = pd.DataFrame({"close_Price": prices[1:]})
    scored = score_forecast_path(
        future,
        last_actual_price=start,
        prediction_config=prediction_config,
    )

    # Short-horizon score from the 30-day snapshot when present (closest
    # stored point to the 10-day ranking window).
    short_row = by_horizon.get(30) or by_horizon.get(60) or ordered[0][1]
    short_days = int(short_row.get("prediction_horizon_days") or scored["short_horizon_days"] or 1)
    short_price = short_row.get("predicted_price")
    if short_price:
        short_return = float(short_price) / start - 1.0
        mean_daily_pct = (short_return / max(short_days, 1)) * 100.0
        scored["short_horizon_days"] = short_days
        scored["short_horizon_return_pct"] = round(short_return * 100.0, 4)
        scored["short_horizon_mean_daily_pct"] = round(mean_daily_pct, 4)
        scored["ranking_score"] = round(mean_daily_pct, 4)

    terminal = by_horizon.get(90) or by_horizon.get(max(by_horizon))
    if terminal and terminal.get("predicted_price"):
        scored["forecast_return_pct"] = round((float(terminal["predicted_price"]) / start - 1.0) * 100.0, 2)

    max_horizon_return = float(getattr(prediction_config, "max_horizon_return", 0.25) or 0.25)
    rail_pin_return = float(getattr(prediction_config, "rail_pin_return", 0.20) or 0.20)
    horizon_frac = (scored.get("forecast_return_pct") or 0.0) / 100.0
    diffs = [prices[i + 1] - prices[i] for i in range(len(prices) - 1)]
    monotonic_up = all(delta >= -1e-9 * start for delta in diffs)
    monotonic_down = all(delta <= 1e-9 * start for delta in diffs)
    scored["path_monotonic"] = bool(monotonic_up or monotonic_down)
    pinned_to_abs_cap = abs(horizon_frac) + 1e-6 >= max_horizon_return
    pinned_to_rail = bool(
        pinned_to_abs_cap or (scored["path_monotonic"] and abs(horizon_frac) + 1e-6 >= rail_pin_return)
    )
    scored["pinned_to_abs_cap"] = pinned_to_abs_cap
    scored["pinned_to_rail"] = pinned_to_rail
    scored["ranking_eligible"] = not pinned_to_rail
    if pinned_to_rail and monotonic_up:
        scored["path_shape"] = "pinned_up"
    elif pinned_to_rail and monotonic_down:
        scored["path_shape"] = "pinned_down"
    elif monotonic_up:
        scored["path_shape"] = "one_way_up"
    elif monotonic_down:
        scored["path_shape"] = "one_way_down"
    else:
        scored["path_shape"] = "two_way"
    return scored



def clip_scaled_features(scaled_features, min_value: float = -1.0, max_value: float = 2.0):
    """Clamp scaled features to a mild extrapolation band to limit OOD blowups."""
    if hasattr(scaled_features, "clip"):
        return scaled_features.clip(min_value, max_value)
    return np.clip(scaled_features, min_value, max_value)


def combine_flat_model_predictions(
    predictions: Mapping[str, float],
    *,
    weights: Mapping[str, float] | None = None,
    max_daily_return: float,
) -> dict[str, object]:
    """Clip flat-model returns and combine them with normalized available weights."""
    raw_predictions = {name: float(value) for name, value in predictions.items()}
    clipped_predictions = {
        name: float(np.clip(value, -max_daily_return, max_daily_return))
        for name, value in raw_predictions.items()
    }

    if weights is not None:
        active_weights = {
            name: float(weights.get(name, 0.0))
            for name in clipped_predictions
            if float(weights.get(name, 0.0)) > 0.0
        }
    else:
        active_weights = {}

    if active_weights:
        weight_sum = sum(active_weights.values())
        normalized_weights = {
            name: weight / weight_sum
            for name, weight in active_weights.items()
        }
    else:
        equal_weight = 1.0 / len(clipped_predictions) if clipped_predictions else 0.0
        normalized_weights = {
            name: equal_weight
            for name in clipped_predictions
        }

    ensemble_prediction = float(
        sum(normalized_weights[name] * clipped_predictions[name] for name in normalized_weights)
    )
    clipped_models = {
        name: (raw_predictions[name], clipped_predictions[name])
        for name in clipped_predictions
        if clipped_predictions[name] != raw_predictions[name]
    }
    return {
        "raw_predictions": raw_predictions,
        "clipped_predictions": clipped_predictions,
        "weights": normalized_weights,
        "ensemble_prediction": ensemble_prediction,
        "clipped_models": clipped_models,
    }


def summarize_scaled_feature_drift(
    scaled_features,
    *,
    feature_names: Sequence[str] | None = None,
    selected_features: Sequence[str] | None = None,
    warn_min: float = -0.1,
    warn_max: float = 1.1,
    clip_min: float = -1.0,
    clip_max: float = 2.0,
) -> dict[str, object]:
    """Summarize selected scaled features that drift outside training range or clip band."""
    if isinstance(scaled_features, pd.DataFrame):
        scaled_frame = scaled_features.copy()
    else:
        scaled_array = np.asarray(scaled_features)
        if scaled_array.ndim == 1:
            scaled_array = scaled_array.reshape(1, -1)
        resolved_feature_names = list(feature_names or [str(index) for index in range(scaled_array.shape[1])])
        scaled_frame = pd.DataFrame(scaled_array, columns=resolved_feature_names)

    if selected_features is not None:
        selected_columns = [feature for feature in selected_features if feature in scaled_frame.columns]
        scaled_frame = scaled_frame.loc[:, selected_columns]

    mild_out_of_range: list[tuple[str, float]] = []
    severe_out_of_range: list[tuple[str, float]] = []

    if scaled_frame.empty:
        return {
            "feature_count": 0,
            "mild_out_of_range": mild_out_of_range,
            "severe_out_of_range": severe_out_of_range,
        }

    numeric_row = scaled_frame.iloc[0].apply(pd.to_numeric, errors="coerce")
    for feature_name, value in numeric_row.items():
        if pd.isna(value):
            continue
        numeric_value = float(value)
        if numeric_value < warn_min or numeric_value > warn_max:
            target = (feature_name, numeric_value)
            if numeric_value < clip_min or numeric_value > clip_max:
                severe_out_of_range.append(target)
            else:
                mild_out_of_range.append(target)

    return {
        "feature_count": len(scaled_frame.columns),
        "mild_out_of_range": mild_out_of_range,
        "severe_out_of_range": severe_out_of_range,
    }


def required_history_periods(selected_features: Sequence[str]) -> list[str]:
    periods = {period for feature, (_days, period) in RETURN_FEATURE_PERIODS.items() if feature in selected_features}
    return sorted(periods)


def _normalize_downloaded_history(history_df) -> pd.DataFrame:
    if history_df is None:
        return pd.DataFrame(columns=["date", "close_Price"])

    normalized = pd.DataFrame(history_df).copy()
    if normalized.empty:
        return pd.DataFrame(columns=["date", "close_Price"])

    if isinstance(normalized.columns, pd.MultiIndex):
        if "Close" in normalized.columns.get_level_values(0):
            normalized = normalized["Close"]
        else:
            return pd.DataFrame(columns=["date", "close_Price"])

    if isinstance(normalized, pd.Series):
        normalized = normalized.to_frame(name="close_Price")

    if "Close" in normalized.columns:
        close_series = normalized["Close"]
    elif "close_Price" in normalized.columns:
        close_series = normalized["close_Price"]
    elif len(normalized.columns) == 1:
        close_series = normalized.iloc[:, 0]
    else:
        return pd.DataFrame(columns=["date", "close_Price"])

    normalized = close_series.reset_index()
    date_col = "Date" if "Date" in normalized.columns else normalized.columns[0]
    price_col = close_series.name if close_series.name in normalized.columns else normalized.columns[-1]
    normalized = normalized.rename(columns={date_col: "date", price_col: "close_Price"})
    normalized = normalized[["date", "close_Price"]]
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
    normalized["close_Price"] = pd.to_numeric(normalized["close_Price"], errors="coerce")
    normalized = normalized.dropna(subset=["date", "close_Price"])
    return normalized.reset_index(drop=True)


def build_prediction_history_cache(
    ticker: str,
    stock_mod_df: pd.DataFrame,
    selected_features: Sequence[str],
    history_fetcher: Callable[..., pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    periods = required_history_periods(selected_features)
    if not periods:
        return {}

    base_history = stock_mod_df[["date", "close_Price"]].copy()
    base_history["date"] = pd.to_datetime(base_history["date"], errors="coerce")
    base_history["close_Price"] = pd.to_numeric(base_history["close_Price"], errors="coerce")
    base_history = base_history.dropna(subset=["date", "close_Price"]).reset_index(drop=True)
    if base_history.empty:
        return {period: pd.DataFrame(columns=["date", "close_Price"]) for period in periods}

    start_date = base_history["date"].iloc[0]
    history_cache: dict[str, pd.DataFrame] = {}
    for period in periods:
        try:
            downloaded = history_fetcher(ticker, period=period, progress=False, auto_adjust=False)
            history_df = _normalize_downloaded_history(downloaded)
        except (ValueError, KeyError, ConnectionError, TimeoutError):
            history_df = pd.DataFrame(columns=["date", "close_Price"])

        if not history_df.empty:
            history_df = history_df.loc[history_df["date"] < start_date]
            history_df = pd.concat([history_df, base_history], ignore_index=True)
        else:
            history_df = base_history.copy()

        history_df = history_df.drop_duplicates(subset=["date"], keep="last")
        history_df = history_df.sort_values("date").reset_index(drop=True)
        history_cache[period] = history_df

    return history_cache


def apply_mean_reversion(
    prediction: float,
    historical_mean: float,
    historical_std: float,
    strength: float,
    threshold_std: float,
    hard_cap_std: float,
) -> float:
    if historical_std <= 0 or np.isnan(historical_std):
        return float(prediction)

    z_score = (prediction - historical_mean) / historical_std
    if abs(z_score) > threshold_std:
        reversion_factor = 1 - (strength * (abs(z_score) - threshold_std))
        reversion_factor = max(0.4, reversion_factor)
        prediction = historical_mean + (prediction - historical_mean) * reversion_factor

    max_prediction = historical_mean + hard_cap_std * historical_std
    min_prediction = historical_mean - hard_cap_std * historical_std
    return float(np.clip(prediction, min_prediction, max_prediction))


def apply_directional_balance(
    prediction: float,
    recent_predictions: Sequence[float],
    max_same_direction: int,
    random_uniform: Callable[[], float] = np.random.random,
) -> float:
    if len(recent_predictions) < max_same_direction:
        return float(prediction)

    recent_directions = [1 if value > 0 else -1 for value in recent_predictions[-max_same_direction:]]
    if not all(direction == recent_directions[0] for direction in recent_directions):
        return float(prediction)

    streak_length = max_same_direction
    for index in range(len(recent_predictions) - max_same_direction - 1, -1, -1):
        if (recent_predictions[index] > 0) == (recent_directions[0] > 0):
            streak_length += 1
        else:
            break

    base_correction = 0.50
    streak_bonus = min(0.30, (streak_length - max_same_direction) * 0.03)
    correction_strength = base_correction + streak_bonus

    if random_uniform() < correction_strength:
        dampening = max(0.3, 0.7 - (streak_length * 0.02))
        prediction = -prediction * dampening

    return float(prediction)


def stabilize_prediction(
    prediction: float,
    recent_predictions: Sequence[float],
    historical_mean: float,
    historical_std: float,
    prediction_config,
    random_uniform: Callable[[], float] = np.random.random,
) -> float:
    stabilized = apply_mean_reversion(
        prediction,
        historical_mean,
        historical_std,
        strength=prediction_config.mean_reversion_strength,
        threshold_std=prediction_config.mean_reversion_threshold_std,
        hard_cap_std=prediction_config.mean_reversion_hard_cap_std,
    )
    stabilized = apply_directional_balance(
        stabilized,
        recent_predictions,
        max_same_direction=prediction_config.max_same_direction_days,
        random_uniform=random_uniform,
    )
    return float(np.clip(stabilized, -prediction_config.max_daily_return, prediction_config.max_daily_return))


def horizon_confidence(day_index: int, prediction_config) -> float:
    """Decaying trust in one-step model outputs as the recursive horizon grows."""
    initial = float(getattr(prediction_config, "initial_confidence", 1.0))
    decay = float(getattr(prediction_config, "confidence_decay_per_day", 0.0))
    minimum = float(getattr(prediction_config, "min_confidence", 0.0))
    return float(max(minimum, initial - max(day_index, 0) * decay))


def apply_horizon_shrinkage(
    prediction: float,
    day_index: int,
    historical_mean: float,
    prediction_config,
) -> float:
    """Blend the daily return toward the historical mean as the forecast walks out."""
    if not getattr(prediction_config, "enable_horizon_shrinkage", True):
        return float(prediction)
    confidence = horizon_confidence(day_index, prediction_config)
    mean = 0.0 if np.isnan(historical_mean) else float(historical_mean)
    return float(confidence * prediction + (1.0 - confidence) * mean)


def clip_compounded_path(
    daily_return: float,
    *,
    start_price: float,
    previous_price: float,
    day_index: int,
    historical_mean: float,
    historical_std: float,
    prediction_config,
) -> dict[str, object]:
    """Cap the recursive price path to a historical random-walk envelope.

    A small positive daily bias compounds to an implausible terminal price
    over 90 trading days. The path must stay inside the tighter of:

    - ``n * mean ± z * std * sqrt(n)`` from close-to-close returns
    - an absolute horizon cap ``± max_horizon_return`` scaled by
      ``sqrt(n / reference_days)`` so a 90-day path cannot exceed ±25%
      even when ``mean``/``std`` are large or mis-scaled
    """
    proposed_return = float(daily_return)
    previous = float(previous_price)
    start = float(start_price)
    if previous <= 0 or start <= 0:
        return {
            "daily_return": proposed_return,
            "new_price": previous * (1.0 + proposed_return),
            "capped": False,
        }

    proposed_price = previous * (1.0 + proposed_return)
    if not getattr(prediction_config, "enable_compounded_path_cap", True):
        return {
            "daily_return": proposed_return,
            "new_price": proposed_price,
            "capped": False,
        }

    horizon_days = max(day_index, 0) + 1
    mean = 0.0 if np.isnan(historical_mean) else float(historical_mean)
    std = 0.0 if np.isnan(historical_std) else max(float(historical_std), 0.0)
    max_z = float(getattr(prediction_config, "max_compounded_z", 2.5))
    expected_log = mean * horizon_days
    vol = std * np.sqrt(horizon_days)
    if vol > 0.0:
        max_log = expected_log + max_z * vol
        min_log = expected_log - max_z * vol
    else:
        max_log = np.inf
        min_log = -np.inf

    max_horizon_return = getattr(prediction_config, "max_horizon_return", 0.25)
    ref_days = float(getattr(prediction_config, "horizon_return_reference_days", 90) or 90)
    if max_horizon_return is not None and float(max_horizon_return) > 0 and ref_days > 0:
        scale = np.sqrt(horizon_days / ref_days)
        abs_max_log = float(np.log1p(float(max_horizon_return))) * scale
        max_log = min(max_log, abs_max_log)
        min_log = max(min_log, -abs_max_log)

    if not np.isfinite(max_log) or not np.isfinite(min_log):
        return {
            "daily_return": proposed_return,
            "new_price": proposed_price,
            "capped": False,
        }

    realized_log = float(np.log(max(proposed_price, 1e-12) / start))
    if min_log <= realized_log <= max_log:
        return {
            "daily_return": proposed_return,
            "new_price": proposed_price,
            "capped": False,
        }

    target_log = min(max(realized_log, min_log), max_log)
    capped_price = start * float(np.exp(target_log))
    capped_return = capped_price / previous - 1.0
    max_daily = float(getattr(prediction_config, "max_daily_return", 0.20))
    capped_return = float(np.clip(capped_return, -max_daily, max_daily))
    return {
        "daily_return": capped_return,
        "new_price": previous * (1.0 + capped_return),
        "capped": True,
    }