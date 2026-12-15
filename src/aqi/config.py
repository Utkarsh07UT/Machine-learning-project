"""Shared constants, CPCB breakpoints, and domain helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

POLLUTANT_COLS: list[str] = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

CORE_POLLUTANTS: list[str] = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]

AQI_BUCKETS: list[str] = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]

SEASON_ORDER: list[str] = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]

SPLIT_DATE = "2025-07-01"
RANDOM_STATE = 42

CITY_COORDS: dict[str, tuple[float, float]] = {
    "Ahmedabad": (23.0225, 72.5714),
    "Aizawl": (23.7271, 92.7176),
    "Amaravati": (16.5062, 80.6480),
    "Amritsar": (31.6340, 74.8723),
    "Bengaluru": (12.9716, 77.5946),
    "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8167, 83.9167),
    "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.6139, 77.2090),
    "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266),
    "Guwahati": (26.1445, 91.7362),
    "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873),
    "Jorapokhar": (23.7000, 86.4167),
    "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639),
    "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376),
    "Shillong": (25.5788, 91.8933),
    "Talcher": (20.9500, 85.2167),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Visakhapatnam": (17.6868, 83.2185),
}

# Official CPCB sub-index breakpoints: (C_low, C_high, I_low, I_high)
CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500)],
    "PM10": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 510, 401, 500)],
    "NO2": [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 520, 401, 500)],
    "SO2": [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2400, 401, 500)],
    "CO": [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10.0, 101, 200), (10.0, 17.0, 201, 300), (17.0, 34.0, 301, 400), (34.0, 50.0, 401, 500)],
    "O3": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "NH3": [(0, 200, 0, 50), (200, 400, 51, 100), (400, 800, 101, 200), (800, 1200, 201, 300), (1200, 1800, 301, 400), (1800, 2400, 401, 500)],
}


def get_indian_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def aqi_to_bucket(aqi: float) -> str:
    """Convert numerical CPCB AQI value into its official 6-class category."""
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


def _vectorized_sub_index(vals: np.ndarray, breakpoints: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Vectorized CPCB linear interpolation sub-index capped at official CPCB max 500."""
    raw = vals.astype(float)
    nan_mask = np.isnan(raw)
    v = np.maximum(0.0, np.where(nan_mask, 0.0, raw))
    out = np.full_like(v, 500.0)
    for c_lo, c_hi, i_lo, i_hi in reversed(breakpoints):
        mask = v <= c_hi
        out[mask] = ((i_hi - i_lo) / (c_hi - c_lo)) * (v[mask] - c_lo) + i_lo
    out = np.minimum(500.0, out)
    out[nan_mask] = np.nan
    return out


def compute_cpcb_aqi_series(df: pd.DataFrame, suffix: str = "") -> np.ndarray:
    """Compute vectorized CPCB max sub-index estimate across available pollutants."""
    sub_arrays = []
    for col, bps in CPCB_BREAKPOINTS.items():
        cname = f"{col}{suffix}"
        if cname in df.columns:
            sub_arrays.append(_vectorized_sub_index(df[cname].to_numpy(), bps))
    if not sub_arrays:
        return np.zeros(len(df), dtype=float)
    stacked = np.vstack(sub_arrays)
    all_nan = np.all(np.isnan(stacked), axis=0)
    res = np.where(all_nan, np.nan, np.nanmax(np.where(np.isnan(stacked), -np.inf, stacked), axis=0))
    return res
