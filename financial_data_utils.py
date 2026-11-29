"""Focused helpers for normalizing financial DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd


def drop_all_null_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Drop only columns that are entirely null."""
    if dataframe.empty:
        return dataframe
    return dataframe.dropna(axis=1, how="all")


def ensure_current_liabilities_column(balancesheet_df: pd.DataFrame) -> pd.DataFrame:
    """Provide stable liquidity columns for downstream balance-sheet calculations."""
    normalized = balancesheet_df.copy()

    if (
        "Derivative Product Liabilities" in normalized.columns
        and "Current Liabilities" not in normalized.columns
    ):
        normalized = normalized.rename(
            columns={"Derivative Product Liabilities": "Current Liabilities"}
        )

    if "Current Liabilities" not in normalized.columns:
        normalized["Current Liabilities"] = 0.0

    cash_columns = (
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
    )
    if cash_columns[0] in normalized.columns and cash_columns[1] not in normalized.columns:
        normalized[cash_columns[1]] = normalized[cash_columns[0]]
    if cash_columns[1] in normalized.columns and cash_columns[0] not in normalized.columns:
        normalized[cash_columns[0]] = normalized[cash_columns[1]]
    for column in cash_columns:
        if column not in normalized.columns:
            normalized[column] = 0.0

    return normalized


def ensure_total_liabilities_column(balancesheet_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure 'Total Liabilities Net Minority Interest' exists via accounting fallbacks."""
    normalized = balancesheet_df.copy()
    target = "Total Liabilities Net Minority Interest"

    if target in normalized.columns:
        liabilities = pd.to_numeric(normalized[target], errors="coerce")
    else:
        liabilities = pd.Series(np.nan, index=normalized.index, dtype="float64")

    if "Total Liabilities" in normalized.columns:
        liabilities = liabilities.fillna(
            pd.to_numeric(normalized["Total Liabilities"], errors="coerce")
        )

    non_current_col = "Total Non Current Liabilities Net Minority Interest"
    if "Current Liabilities" in normalized.columns and non_current_col in normalized.columns:
        curr_liab = pd.to_numeric(normalized["Current Liabilities"], errors="coerce")
        non_curr_liab = pd.to_numeric(normalized[non_current_col], errors="coerce")
        liabilities = liabilities.fillna(curr_liab + non_curr_liab)

    if "Total Assets" in normalized.columns:
        total_assets = pd.to_numeric(normalized["Total Assets"], errors="coerce")
        for equity_col in ("Total Equity Gross Minority Interest", "Stockholders Equity"):
            if equity_col in normalized.columns:
                equity = pd.to_numeric(normalized[equity_col], errors="coerce")
                liabilities = liabilities.fillna(total_assets - equity)

    normalized[target] = liabilities
    return normalized


def _align_shares_by_quarter(
    target_df: pd.DataFrame,
    share_lookup: pd.DataFrame,
) -> pd.Series:
    """Align positive diluted shares onto target_df preserving its original index order."""
    if target_df.empty or share_lookup.empty or "fiscal_quarter_end" not in target_df.columns:
        return pd.Series(np.nan, index=target_df.index, dtype="float64")

    target_dates = pd.DataFrame(
        {
            "_orig_pos": np.arange(len(target_df)),
            "_norm_date": pd.to_datetime(target_df["fiscal_quarter_end"], errors="coerce"),
        }
    )
    valid_mask = target_dates["_norm_date"].notna()
    aligned = pd.Series(np.nan, index=target_df.index, dtype="float64")
    if not valid_mask.any():
        return aligned

    valid_sorted = target_dates.loc[valid_mask].sort_values("_norm_date")
    merged = pd.merge_asof(
        valid_sorted,
        share_lookup,
        on="_norm_date",
        direction="backward",
    )
    earliest_shares = float(share_lookup["_shares"].iloc[0])
    merged["_shares"] = merged["_shares"].fillna(earliest_shares)
    merged = merged.sort_values("_orig_pos")

    aligned.iloc[merged["_orig_pos"].to_numpy()] = merged["_shares"].to_numpy(dtype="float64")
    return aligned


def _safe_per_share_fill(
    dataframe: pd.DataFrame,
    target_col: str,
    numerator_col: str,
    shares: pd.Series,
) -> None:
    """Fill missing per-share values in target_col from numerator_col / shares in place."""
    if numerator_col not in dataframe.columns:
        return

    existing = (
        pd.to_numeric(dataframe[target_col], errors="coerce")
        if target_col in dataframe.columns
        else pd.Series(np.nan, index=dataframe.index, dtype="float64")
    )
    numerator = pd.to_numeric(dataframe[numerator_col], errors="coerce")
    valid_shares = shares.where(shares > 0)
    derived = numerator / valid_shares
    derived = derived.replace([np.inf, -np.inf], np.nan)
    dataframe[target_col] = existing.fillna(derived)


def populate_quarterly_per_share_metrics(
    income_df: pd.DataFrame,
    balancesheet_df: pd.DataFrame | None = None,
    cashflow_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Populate missing quarterly TTM per-share metrics without altering row ordering."""
    income_out = income_df.copy() if income_df is not None else pd.DataFrame()
    bs_out = balancesheet_df.copy() if balancesheet_df is not None else None
    cf_out = cashflow_df.copy() if cashflow_df is not None else None

    if (
        income_out.empty
        or "fiscal_quarter_end" not in income_out.columns
        or "shares_diluted" not in income_out.columns
    ):
        return income_out, bs_out, cf_out

    share_frame = pd.DataFrame(
        {
            "_norm_date": pd.to_datetime(income_out["fiscal_quarter_end"], errors="coerce"),
            "_shares": pd.to_numeric(income_out["shares_diluted"], errors="coerce"),
        }
    )
    share_frame.loc[share_frame["_shares"] <= 0, "_shares"] = np.nan
    share_frame = (
        share_frame.dropna(subset=["_norm_date"])
        .sort_values("_norm_date")
        .drop_duplicates(subset=["_norm_date"], keep="last")
    )
    share_frame["_shares"] = share_frame["_shares"].ffill().bfill()
    share_lookup = share_frame.dropna(subset=["_shares"]).reset_index(drop=True)

    if share_lookup.empty:
        return income_out, bs_out, cf_out

    income_shares = _align_shares_by_quarter(income_out, share_lookup)
    _safe_per_share_fill(income_out, "eps_diluted_ttm", "net_income_ttm", income_shares)
    _safe_per_share_fill(income_out, "eps_basic_ttm", "net_income_ttm", income_shares)

    if bs_out is not None and not bs_out.empty:
        bs_shares = _align_shares_by_quarter(bs_out, share_lookup)
        equity_col = (
            "total_equity"
            if "total_equity" in bs_out.columns
            else ("stockholders_equity" if "stockholders_equity" in bs_out.columns else None)
        )
        if equity_col is not None:
            _safe_per_share_fill(bs_out, "book_value_per_share", equity_col, bs_shares)

    if cf_out is not None and not cf_out.empty:
        cf_shares = _align_shares_by_quarter(cf_out, share_lookup)
        _safe_per_share_fill(cf_out, "fcf_per_share_ttm", "free_cash_flow_ttm", cf_shares)
        _safe_per_share_fill(cf_out, "ocf_per_share_ttm", "operating_cash_flow_ttm", cf_shares)

    return income_out, bs_out, cf_out


def calculate_available_annual_ratios(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate whichever annual valuation ratios have the required inputs."""
    result = dataframe.copy()
    ratio_specs = {
        "P/S": ("close_Price", "revenue", "average_shares"),
        "P/E": ("close_Price", "eps"),
        "P/B": ("close_Price", "book_Value_Per_Share"),
        "P/FCF": ("close_Price", "free_Cash_Flow_Per_Share"),
    }

    for ratio_name in ratio_specs:
        if ratio_name not in result.columns:
            result[ratio_name] = np.nan

    for ratio_name, required_columns in ratio_specs.items():
        if not set(required_columns).issubset(result.columns):
            continue

        if ratio_name == "P/S":
            result[ratio_name] = result["close_Price"] / (result["revenue"] / result["average_shares"])
        elif ratio_name == "P/E":
            result[ratio_name] = result["close_Price"] / result["eps"]
        elif ratio_name == "P/B":
            result[ratio_name] = result["close_Price"] / result["book_Value_Per_Share"]
        elif ratio_name == "P/FCF":
            result[ratio_name] = result["close_Price"] / result["free_Cash_Flow_Per_Share"]

    ratio_columns = list(ratio_specs.keys())
    result[ratio_columns] = result[ratio_columns].replace([np.inf, -np.inf], np.nan)
    result[ratio_columns] = result[ratio_columns].shift(1)
    return result