"""Vectorized, strictly causal feature engineering for next-day AQI forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.aqi.config import (
    POLLUTANT_COLS,
    aqi_to_bucket,
    compute_cpcb_aqi_series,
    get_indian_season,
)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build strictly causal features from <= T-1 plus known calendar attributes of T.

    Includes multi-day lags (1, 2, 3, 7), rolling means/min/max/std, exponentially
    weighted moving averages (EWMA), day-over-day momentum diffs, pollutant ratios,
    CPCB sub-index proxy on T-1 pollutants, and expanding city baselines.
    """
    work = df.copy().sort_values(["City", "Date"]).reset_index(drop=True)

    # Calendar features of target date T
    work["Month"] = work["Date"].dt.month
    work["DayOfWeek"] = work["Date"].dt.dayofweek
    work["IsWeekend"] = (work["DayOfWeek"] >= 5).astype(int)
    work["Season"] = work["Month"].map(get_indian_season)
    work["Month_sin"] = np.sin(2 * np.pi * work["Month"] / 12.0)
    work["Month_cos"] = np.cos(2 * np.pi * work["Month"] / 12.0)

    grp = work.groupby("City", sort=False)

    # Vectorized AQI lags (1, 2, 3, 7 days before T)
    work["AQI_lag_1"] = grp["AQI"].shift(1)
    work["AQI_lag_2"] = grp["AQI"].shift(2)
    work["AQI_lag_3"] = grp["AQI"].shift(3)
    work["AQI_lag_7"] = grp["AQI"].shift(7)

    # Causal shifted series for rolling & EWMA calculations
    aqi_shifted = grp["AQI"].shift(1)
    pm25_shifted = grp["PM2.5"].shift(1)

    work["AQI_roll_mean_3"] = aqi_shifted.groupby(work["City"]).rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
    work["AQI_roll_mean_7"] = aqi_shifted.groupby(work["City"]).rolling(7, min_periods=3).mean().reset_index(level=0, drop=True)
    work["AQI_roll_std_7"] = aqi_shifted.groupby(work["City"]).rolling(7, min_periods=3).std().reset_index(level=0, drop=True)
    work["AQI_roll_max_7"] = aqi_shifted.groupby(work["City"]).rolling(7, min_periods=3).max().reset_index(level=0, drop=True)
    work["AQI_roll_min_7"] = aqi_shifted.groupby(work["City"]).rolling(7, min_periods=3).min().reset_index(level=0, drop=True)
    work["PM25_roll_mean_7"] = pm25_shifted.groupby(work["City"]).rolling(7, min_periods=3).mean().reset_index(level=0, drop=True)

    # Exponentially weighted moving averages (higher weight on recent days)
    work["AQI_ewm_3"] = aqi_shifted.groupby(work["City"]).transform(lambda s: s.ewm(span=3, min_periods=1).mean())
    work["AQI_ewm_7"] = aqi_shifted.groupby(work["City"]).transform(lambda s: s.ewm(span=7, min_periods=2).mean())
    work["PM25_ewm_3"] = pm25_shifted.groupby(work["City"]).transform(lambda s: s.ewm(span=3, min_periods=1).mean())

    # Momentum / spike velocity indicators
    work["AQI_diff_1"] = work["AQI_lag_1"] - work["AQI_lag_2"]
    work["AQI_diff_3"] = work["AQI_lag_1"] - work["AQI_lag_3"]

    # Causal expanding city baseline (no future leakage)
    work["City_expanding_mean"] = aqi_shifted.groupby(work["City"]).expanding(min_periods=5).mean().reset_index(level=0, drop=True)
    work["AQI_rel_to_city"] = work["AQI_lag_1"] / (work["City_expanding_mean"] + 1.0)

    # Yesterday's (T-1) pollutants + PM2.5 momentum & ratios
    prev_pollutant_cols = []
    for col in POLLUTANT_COLS:
        prev_name = f"{col}_prev1"
        work[prev_name] = grp[col].shift(1)
        prev_pollutant_cols.append(prev_name)

    work["PM25_diff_1"] = work["PM2.5_prev1"] - grp["PM2.5"].shift(2)
    work["PM_ratio"] = work["PM2.5_prev1"] / (work["PM10_prev1"] + 1.0)
    work["AQI_cpcb_prev1"] = compute_cpcb_aqi_series(work, suffix="_prev1")

    # Target: observed AQI and CPCB category on day T
    work = work[work["AQI"].notna()].copy()
    work["AQI_Bucket"] = work["AQI"].map(aqi_to_bucket)

    numeric_features = [
        "Month",
        "DayOfWeek",
        "IsWeekend",
        "Month_sin",
        "Month_cos",
        "AQI_lag_1",
        "AQI_lag_2",
        "AQI_lag_3",
        "AQI_lag_7",
        "AQI_roll_mean_3",
        "AQI_roll_mean_7",
        "AQI_roll_std_7",
        "AQI_roll_max_7",
        "AQI_roll_min_7",
        "PM25_roll_mean_7",
        "AQI_ewm_3",
        "AQI_ewm_7",
        "PM25_ewm_3",
        "AQI_diff_1",
        "AQI_diff_3",
        "City_expanding_mean",
        "AQI_rel_to_city",
        "PM25_diff_1",
        "PM_ratio",
        "AQI_cpcb_prev1",
    ] + prev_pollutant_cols

    categorical_features = ["City", "Season"]

    model_df = (
        work.dropna(subset=numeric_features + ["AQI", "AQI_Bucket"])
        .sort_values(["Date", "City"])
        .reset_index(drop=True)
    )
    return model_df, numeric_features, categorical_features
