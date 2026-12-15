"""Data loading, imputation benchmarking, leak-free cleaning, and outlier handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.aqi.config import CORE_POLLUTANTS, POLLUTANT_COLS, RANDOM_STATE, SPLIT_DATE


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load city_day.csv, parse Date, and sort chronologically per city."""
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["City", "Date"]).reset_index(drop=True)


def benchmark_imputation_methods(
    df: pd.DataFrame, mask_frac: float = 0.15, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, str]:
    """Compare city-wise linear interpolation vs. forward-fill on masked training values."""
    train_df = df[df["Date"] < SPLIT_DATE].copy().sort_values(["City", "Date"])
    rng = np.random.default_rng(seed)

    masked_df = train_df.copy()
    masks: dict[str, tuple[pd.Index, pd.Series]] = {}
    for col in CORE_POLLUTANTS:
        valid_idx = train_df.index[train_df[col].notna()]
        n_mask = max(1, int(len(valid_idx) * mask_frac))
        chosen = rng.choice(valid_idx, size=n_mask, replace=False)
        masks[col] = (pd.Index(chosen), train_df.loc[chosen, col].copy())
        masked_df.loc[chosen, col] = np.nan

    interp_df = masked_df.copy()
    ffill_df = masked_df.copy()
    for col in CORE_POLLUTANTS:
        interp_df[col] = (
            interp_df.groupby("City")[col]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
            .fillna(interp_df[col].median())
        )
        ffill_df[col] = (
            ffill_df.groupby("City")[col]
            .transform(lambda s: s.ffill().bfill())
            .fillna(ffill_df[col].median())
        )

    rows = []
    for method_name, cand_df in [
        ("Linear Interpolation", interp_df),
        ("Forward-Fill", ffill_df),
    ]:
        all_true, all_pred = [], []
        for col in CORE_POLLUTANTS:
            idx, y_true = masks[col]
            y_pred = cand_df.loc[idx, col]
            rows.append(
                {
                    "Method": method_name,
                    "Pollutant": col,
                    "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
                    "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
                }
            )
            all_true.append(y_true.to_numpy())
            all_pred.append(y_pred.to_numpy())
        y_t = np.concatenate(all_true)
        y_p = np.concatenate(all_pred)
        rows.append(
            {
                "Method": method_name,
                "Pollutant": "OVERALL",
                "MAE": round(float(mean_absolute_error(y_t, y_p)), 3),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 3),
            }
        )

    res_df = pd.DataFrame(rows)
    overall = res_df[res_df["Pollutant"] == "OVERALL"].set_index("Method")
    return res_df, str(overall["RMSE"].idxmin())


def impute_and_clean(
    df: pd.DataFrame, split_date: str = SPLIT_DATE
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute pollutants without train/test leakage and clip extreme sensor glitches.

    Uses contiguous daily reindexing per city, linear interpolation inside the
    training window, causal forward-fill inside the test window, and domain-aware
    clipping at the training 99.8th percentile (preserving real CO/PM peaks)
    while leaving target AQI completely uncapped.
    """
    work = df.copy().sort_values(["City", "Date"]).reset_index(drop=True)

    # Vectorized contiguous daily reindexing via MultiIndex
    city_bounds = work.groupby("City", sort=False)["Date"].agg(["min", "max"])
    full_index = pd.MultiIndex.from_tuples(
        [
            (city, dt)
            for city, row in city_bounds.iterrows()
            for dt in pd.date_range(row["min"], row["max"], freq="D")
        ],
        names=["City", "Date"],
    )
    work = work.set_index(["City", "Date"]).reindex(full_index).reset_index()

    is_train = work["Date"] < split_date
    train_part = work[is_train].copy()
    test_part = work[~is_train].copy()

    city_medians = train_part.groupby("City")[POLLUTANT_COLS].median()
    global_medians = train_part[POLLUTANT_COLS].median()

    has_core_obs = train_part["PM2.5"].notna() | train_part["PM10"].notna()
    has_core_test = test_part["PM2.5"].notna() | test_part["PM10"].notna()

    for col in POLLUTANT_COLS:
        tr_imp = train_part.groupby("City")[col].transform(
            lambda s: s.interpolate(method="linear", limit=14, limit_area="inside")
        )
        te_imp = test_part.groupby("City")[col].transform(lambda s: s.ffill(limit=14))
        # Preserve multi-year no-sensor gaps (e.g., 2020-07..2022-08 CPCB bulletin-only period)
        # without injecting static city medians, while filling isolated missing gas sensors on observed days.
        if col in CORE_POLLUTANTS:
            tr_fill = tr_imp.where(~has_core_obs, tr_imp.fillna(train_part["City"].map(city_medians[col])).fillna(global_medians[col]))
            te_fill = te_imp.where(~has_core_test, te_imp.fillna(test_part["City"].map(city_medians[col])).fillna(global_medians[col]))
            train_part[col] = tr_fill
            test_part[col] = te_fill
        else:
            train_part[col] = tr_imp.fillna(train_part["City"].map(city_medians[col])).fillna(global_medians[col])
            test_part[col] = te_imp.fillna(test_part["City"].map(city_medians[col])).fillna(global_medians[col])

    cleaned = (
        pd.concat([train_part, test_part], ignore_index=True)
        .sort_values(["City", "Date"])
        .reset_index(drop=True)
    )

    aqi_valid = cleaned.loc[cleaned["Date"] < split_date, "AQI"].dropna()
    q1, q3 = aqi_valid.quantile(0.25), aqi_valid.quantile(0.75)
    iqr_upper = float(q3 + 1.5 * (q3 - q1))
    iqr_outlier_count = int((cleaned["AQI"] > iqr_upper).sum())

    caps = {}
    for col in POLLUTANT_COLS:
        upper = float(cleaned.loc[cleaned["Date"] < split_date, col].quantile(0.998))
        caps[col] = upper
        cleaned[col] = cleaned[col].clip(lower=0.0, upper=upper)

    outlier_info = {
        "aqi_iqr_upper_bound": round(iqr_upper, 2),
        "aqi_rows_above_iqr_bound": iqr_outlier_count,
        "handling_strategy": (
            "Clipped input pollutants to [0, train 99.8th percentile]; preserved "
            "all extreme AQI target values so severe pollution episodes remain evaluated."
        ),
        "pollutant_upper_caps": {k: round(v, 2) for k, v in caps.items()},
    }
    return cleaned, outlier_info
