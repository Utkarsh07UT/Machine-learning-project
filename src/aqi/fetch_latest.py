"""Fetch 2022–2026 daily telemetry from Open-Meteo and unify with official CPCB 2015–2026 bulletins."""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.aqi.config import CITY_COORDS, POLLUTANT_COLS, aqi_to_bucket, compute_cpcb_aqi_series

CPCB_BULLETINS_URL = (
    "https://raw.githubusercontent.com/urbanemissionsinfo/AQI_bulletins/"
    "master/data/Processed/AllIndiaBulletinsMaster2026_openrefined.csv"
)


def fetch_city_open_meteo(city: str, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """Download hourly Open-Meteo CAMS pollutants and aggregate to 24h-mean daily metrics."""
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
        f"&start_date={start_date}&end_date={end_date}&timezone=Asia%2FKolkata"
    )
    req = urllib.request.urlopen(url, timeout=30)
    payload = json.loads(req.read().decode("utf-8"))
    hourly = payload["hourly"]

    hdf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(hourly["time"]),
            "PM2.5": hourly["pm2_5"],
            "PM10": hourly["pm10"],
            "CO": np.array(hourly["carbon_monoxide"], dtype=float) / 1000.0,  # ug/m3 -> mg/m3
            "NO2": hourly["nitrogen_dioxide"],
            "SO2": hourly["sulphur_dioxide"],
            "O3": hourly["ozone"],
        }
    )
    hdf = hdf.dropna(subset=["PM2.5", "PM10"], how="all")
    hdf["Date"] = hdf["timestamp"].dt.strftime("%Y-%m-%d")

    # Use 24h daily mean across all pollutants; afternoon O3 8h-max on coarse CAMS
    # severely over-inflates clean Indian coastal cities (>87% O3 dominance).
    daily = hdf.groupby("Date", as_index=False).agg(
        {
            "PM2.5": "mean",
            "PM10": "mean",
            "NO2": "mean",
            "SO2": "mean",
            "CO": "mean",
            "O3": "mean",
        }
    )
    daily["City"] = city
    for col in POLLUTANT_COLS:
        if col not in daily.columns:
            daily[col] = np.nan

    daily["AQI"] = np.clip(np.round(compute_cpcb_aqi_series(daily), 0), 0.0, 500.0)
    daily["AQI_Bucket"] = daily["AQI"].map(aqi_to_bucket)
    cols = ["City", "Date"] + POLLUTANT_COLS + ["AQI", "AQI_Bucket"]
    return daily[cols].round(2)


def fetch_cpcb_bulletins(
    cache_csv: Path = ROOT_DIR / "data" / "cpcb_bulletins_2015_2026.csv",
) -> pd.DataFrame:
    """Fetch official CPCB Daily National AQI Bulletins (2015–2026) filtered to our 26 cities."""
    print(f"Downloading official CPCB daily AQI bulletins from {CPCB_BULLETINS_URL} ...", flush=True)
    with urllib.request.urlopen(CPCB_BULLETINS_URL, timeout=60) as resp:
        raw_bytes = resp.read()
    bdf = pd.read_csv(io.BytesIO(raw_bytes))
    bdf["City"] = bdf["city"].astype(str).str.strip()
    bdf["Date"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
    bdf["CPCB_AQI"] = np.clip(pd.to_numeric(bdf["aqi"], errors="coerce"), 0.0, 500.0)
    bdf = (
        bdf[bdf["City"].isin(CITY_COORDS.keys()) & bdf["CPCB_AQI"].notna()]
        .drop_duplicates(subset=["City", "Date"], keep="last")
        .sort_values(["City", "Date"])
        .reset_index(drop=True)
    )
    bdf[["City", "Date", "CPCB_AQI", "aqi_category", "prominent_pollutant", "no_stations"]].to_csv(
        cache_csv, index=False
    )
    print(
        f"Official CPCB bulletins: {len(bdf)} rows ({bdf['Date'].min()} to {bdf['Date'].max()}) across {bdf['City'].nunique()} cities",
        flush=True,
    )
    return bdf[["City", "Date", "CPCB_AQI"]]


def build_latest_dataset(
    base_csv: Path = ROOT_DIR / "data" / "city_day.csv",
    out_csv: Path = ROOT_DIR / "data" / "india_aqi_2015_2026.csv",
    start_date: str = "2022-08-04",
    end_date: str = "2026-12-13",
) -> pd.DataFrame:
    """Unify CPCB city_day (2015–2020), Official CPCB Bulletins (2015–2026), and Open-Meteo (2022–2026)."""
    hist_df = pd.read_csv(base_csv)
    hist_max = str(hist_df["Date"].max())
    print(f"Historical CPCB city_day rows: {len(hist_df)} ({hist_df['Date'].min()} to {hist_max})", flush=True)

    recent_frames = []
    for idx, (city, (lat, lon)) in enumerate(CITY_COORDS.items(), start=1):
        for attempt in range(3):
            try:
                cdf = fetch_city_open_meteo(city, lat, lon, start_date, end_date)
                recent_frames.append(cdf)
                print(
                    f"[{idx}/{len(CITY_COORDS)}] Fetched {city}: {len(cdf)} daily rows ({cdf['Date'].min()}..{cdf['Date'].max()})",
                    flush=True,
                )
                break
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"Failed fetching {city}: {exc}") from exc
                time.sleep(1.5)

    recent_df = pd.concat(recent_frames, ignore_index=True)
    combined = pd.concat([hist_df, recent_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["City", "Date"], keep="last")

    # Merge official CPCB Daily Bulletins across 2015–2026-10-25
    cpcb_df = fetch_cpcb_bulletins()
    combined = pd.merge(combined, cpcb_df, on=["City", "Date"], how="outer")

    # Enforce ground-truth CPCB priority:
    # - For 2015..2020-07-01: keep city_day AQI (capped 0..500) where present, fill missing from official bulletins
    # - After 2020-07-01: prefer official CPCB bulletin AQI (fills 2020-2022 gap & eliminates CAMS O3/PM10 bias)
    post_hist = combined["Date"] > hist_max
    combined["AQI"] = np.clip(pd.to_numeric(combined["AQI"], errors="coerce"), 0.0, 500.0)
    use_bulletin = combined["CPCB_AQI"].notna() & (post_hist | combined["AQI"].isna())
    combined.loc[use_bulletin, "AQI"] = combined.loc[use_bulletin, "CPCB_AQI"]
    combined = combined.drop(columns=["CPCB_AQI"])

    combined["AQI_Bucket"] = combined["AQI"].map(
        lambda v: aqi_to_bucket(float(v)) if pd.notna(v) else np.nan
    )
    cols = ["City", "Date"] + POLLUTANT_COLS + ["AQI", "AQI_Bucket"]
    combined = combined[cols].sort_values(["City", "Date"]).reset_index(drop=True)
    combined.to_csv(out_csv, index=False)
    print(
        f"Saved unified dataset: {out_csv} ({len(combined)} rows, {combined['Date'].min()} to {combined['Date'].max()})",
        flush=True,
    )
    return combined


if __name__ == "__main__":
    build_latest_dataset()
