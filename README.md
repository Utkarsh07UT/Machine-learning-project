# AeroMetrix — Air Quality Index (AQI) Forecasting for Indian Cities

An end-to-end, leak-free machine learning pipeline and full-stack web platform for forecasting **next-day Air Quality Index (`AQI(T)`)** and classifying **CPCB 6-level severity categories** (`Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, `Severe`) across **26 Indian cities** using unified **2015–2026** air quality data.

> **Core Distinction:** Computing AQI from *today's* pollutants is just a deterministic CPCB formula lookup. This project forecasts **tomorrow's (or target date `T`'s) AQI** strictly from **prior observations (`<= T−1`)** and known calendar/seasonal context, validated under an out-of-time chronological split (`< 2025-07-01` train / `>= 2025-07-01` test).

---

## System Architecture

![System Architecture](outputs/plots/fig_system_architecture.png)

The project spans four tightly integrated layers:
1. **Data Unification (`src/aqi/fetch_latest.py`)** — Combines historical CPCB station monitoring, official CPCB Daily National AQI Bulletins, and 24-hour mean Open-Meteo CAMS telemetry into `data/india_aqi_2015_2026.csv`.
2. **Leak-Free ML Pipeline (`src/aqi/preprocessing.py`, `features.py`, `modeling.py`)** — Benchmarks imputation methods, engineers 37 causal temporal features + 2 categorical features, tunes 6 regression and 6 classification models using `TimeSeriesSplit`, and generates diagnostic plots.
3. **Zero-Python Web Export (`src/aqi/export_web.py` + `web/src/lib/mlEngine.ts`)** — Serializes the trained XGBoost ensembles and preprocessing statistics into `web/src/data/model_bundle.json` for sub-millisecond pure TypeScript inference (verified against Python via `pytest`).
4. **Interactive Web Application (`web/`)** — A Next.js 15 / React 19 dashboard (**AeroMetrix**) with live WAQI ground-station telemetry, interactive EDA/Model Lab tabs, and historical backtesting.

---

## Datasets Used & Why

A common pitfall in Indian AQI projects is relying solely on the popular Kaggle `city_day.csv` dataset, which stops on **July 1, 2020**. To build a model grounded on real Indian monitoring standards through **December 2026**, we unified three complementary sources:

| Dataset / Source | Coverage | Role & Why We Chose It |
| :--- | :--- | :--- |
| **CPCB `city_day.csv`** (`data/city_day.csv`) | `2015-01-01` to `2020-07-01` | Provides rich multi-pollutant station observations (`PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`) and historical CPCB AQI across 26 Indian cities. |
| **Official CPCB Daily Bulletins** (`data/cpcb_bulletins_2015_2026.csv`) | `2015` to `2026-10-25` (`77,121` rows) | Sourced from official CPCB National AQI Bulletins (`urbanemissionsinfo/AQI_bulletins`). Grounds the target `AQI` on India's official 0–500 24-hour CPCB scale, bridges the 2020–2022 monitoring gap, and removes satellite/reanalysis `O3`/`PM10` bias post-2020. |
| **Open-Meteo CAMS Air Quality API** (via `src/aqi/fetch_latest.py`) | `2022-08-04` to `2026-12-13` | Supplies continuous hourly pollutant concentrations (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`) aggregated to **24-hour daily means** (`Asia/Kolkata` timezone) for recent years. *Why 24h mean instead of afternoon 8h max?* Using 8h-max ozone on coarse CAMS grids inflated clean coastal cities (`>87%` O₃ dominance); 24h daily averaging matches official CPCB dynamics. |
| **Unified Dataset** (`data/india_aqi_2015_2026.csv`) | `2015-01-01` to `2026-12-13` (`89,353` rows × `16` cols) | Master dataset across **26 cities** enforcing CPCB bulletin ground-truth priority after `2020-07-01` and valid `[0, 500]` AQI bounds. |

**26 Covered Cities:** Ahmedabad, Aizawl, Amaravati, Amritsar, Bengaluru, Bhopal, Brajrajnagar, Chandigarh, Chennai, Coimbatore, Delhi, Ernakulam, Gurugram, Guwahati, Hyderabad, Jaipur, Jorapokhar, Kochi, Kolkata, Lucknow, Mumbai, Patna, Shillong, Talcher, Thiruvananthapuram, and Visakhapatnam.

---

## How the ML Pipeline Works

Running `python src/aqi_pipeline.py` executes the full workflow end-to-end:

### 1. Imputation Benchmark & Leak-Free Cleaning (`src/aqi/preprocessing.py`)
Before touching the test period, `benchmark_imputation_methods()` masks **15%** of non-null core pollutant values in the training split (`< 2025-07-01`) and compares city-wise **Linear Interpolation** against **Forward-Fill**:

| Method | Overall MAE | Overall RMSE | Outcome |
| :--- | :---: | :---: | :--- |
| **Linear Interpolation** | **6.000** | **17.827** | **Selected** |
| Forward-Fill | 8.090 | 24.028 | Baseline |

In `impute_and_clean()`:
- **Contiguous Daily Reindexing:** Builds a dense `(City, Date)` MultiIndex so lags (`T−1`, `T−3`, `T−7`) represent true calendar days rather than row offsets across missing dates.
- **Zero-Leakage Split Imputation:** Training rows (`< 2025-07-01`) use centered linear interpolation (`limit=14, limit_area="inside"`), whereas test rows (`>= 2025-07-01`) use **strictly causal forward-fill** (`ffill(limit=14)`).
- **Gap Preservation:** Multi-year bulletin-only windows (`2020-07` to `2022-08`) are not backfilled with flat city medians for core pollutants.
- **Domain-Aware Outlier Handling:** Input pollutant spikes are clipped to `[0, train 99.8th percentile]`, while **target `AQI` values are never clipped** so severe Delhi/NCR pollution episodes remain honestly evaluated.

### 2. Strictly Causal Feature Engineering (`src/aqi/features.py`)

![Causal Split](outputs/plots/fig_causal_split.png)

Every feature for target day `T` is computed strictly from `<= T−1` via `.shift(1)` (verified by `test_causal_feature_no_target_leakage` in `tests/test_pipeline.py`) alongside known calendar properties of `T`:

- **37 Numeric Features:**
  - **Calendar of `T`:** `Month`, `DayOfWeek`, `IsWeekend`, cyclical `Month_sin`, `Month_cos`.
  - **AQI Lags:** `AQI_lag_1`, `AQI_lag_2`, `AQI_lag_3`, `AQI_lag_7`.
  - **Rolling Windows (`<= T−1`):** `AQI_roll_mean_3`, `AQI_roll_mean_7`, `AQI_roll_std_7`, `AQI_roll_max_7`, `AQI_roll_min_7`, `PM25_roll_mean_7`.
  - **Exponentially Weighted Moving Averages:** `AQI_ewm_3`, `AQI_ewm_7`, `PM25_ewm_3`.
  - **Momentum & Ratios:** `AQI_diff_1`, `AQI_diff_3`, `PM25_diff_1`, `PM_ratio` (`PM2.5_prev1 / (PM10_prev1 + 1)`).
  - **Expanding City Baseline:** `City_expanding_mean` and `AQI_rel_to_city`.
  - **CPCB Sub-Index Proxy & Lagged Pollutants:** `AQI_cpcb_prev1` (official CPCB piecewise linear max sub-index on `T−1` pollutants) plus all 12 `_prev1` pollutant readings (`PM2.5_prev1` … `Xylene_prev1`).
- **2 Categorical Features:** `City` and `Season` (`Winter`, `Summer`, `Monsoon`, `Post-Monsoon`), one-hot encoded inside `ColumnTransformer`.

After dropping incomplete initial lag windows, the modeling dataset contains **`50,826` training rows** (`< 2025-07-01`) and **`13,806` unseen test rows** (`>= 2025-07-01`).

### 3. Chronological Training & Hyperparameter Tuning (`src/aqi/modeling.py`)
All 6 regression and 6 classification models are tuned using `TimeSeriesSplit` cross-validation (never random K-Fold) inside scikit-learn `Pipeline` + `ColumnTransformer` wrappers (`SimpleImputer(strategy="median")` + `StandardScaler` where distance/margin-sensitive). Note that RBF `SVR` / `SVC` use the latest 15,000 chronological training rows for tractable `O(n²–n³)` scaling.

---

## Evaluation Results (`n = 13,806` Test Days, Jul 2025 – Dec 2026)

### Regression Benchmark (Predicting Next-Day Numerical `AQI`)

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **17.033** | **26.573** | **0.8238** |
| Random Forest | 17.054 | 26.817 | 0.8206 |
| Linear Regression | 17.453 | 27.140 | 0.8162 |
| SVR (SVM) | 17.430 | 27.218 | 0.8152 |
| Decision Tree | 18.170 | 28.638 | 0.7954 |
| KNN | 19.352 | 28.660 | 0.7951 |

### Classification Benchmark (Predicting 6 CPCB `AQI_Bucket` Classes)

| Model | Accuracy | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **75.70%** | **0.7567** | **0.6417** |
| Random Forest | 75.61% | 0.7550 | 0.6022 |
| Decision Tree | 74.24% | 0.7416 | **0.6431** |
| Logistic Regression | 73.52% | 0.7334 | 0.5556 |
| SVC (SVM) | 71.91% | 0.7179 | 0.5902 |
| KNN | 69.53% | 0.6941 | 0.5433 |

### Key Diagnostics & Error Analysis (`outputs/metrics_summary.json`)
- **Top Predictive Features (XGBoost Regressor):** `AQI_lag_1` (`0.398`), `AQI_ewm_3` (`0.350`), `AQI_ewm_7` (`0.081`), `AQI_roll_mean_3` (`0.036`), and `AQI_cpcb_prev1` (`0.017`).
- **Seasonal Error Pattern:** Monsoon (`RMSE = 21.328`) and Summer (`24.787`) are substantially easier to forecast than Post-Monsoon (`31.284`) and Winter (`31.419`), when thermal inversions and biomass burning cause abrupt spikes.
- **City-Level Contrast:** Southern/coastal cities exhibit low error (Ernakulam `RMSE = 9.485`, Kochi `9.799`, Hyderabad `9.872`, Bengaluru `11.098`), whereas Indo-Gangetic / NCR hubs have higher variance (Gurugram `50.639`, Delhi `41.449`; Delhi Post-Monsoon/Winter `RMSE = 45.597`, severe `AQI > 400` `MAE = 64.798`).

<p align="center">
  <img src="outputs/plots/eda_city_trends.png" width="49%" alt="EDA City Trends" />
  <img src="outputs/plots/eda_seasonal_monthly.png" width="49%" alt="EDA Seasonal Patterns" />
</p>
<p align="center">
  <img src="outputs/plots/eval_actual_vs_predicted.png" width="49%" alt="Actual vs Predicted" />
  <img src="outputs/plots/eval_feature_importance.png" width="49%" alt="Feature Importance" />
</p>
<p align="center">
  <img src="outputs/plots/eval_confusion_matrix.png" width="49%" alt="Confusion Matrix" />
  <img src="outputs/plots/eval_residuals.png" width="49%" alt="Residuals by Season" />
</p>

---

## How the Web Application Works (AeroMetrix — `web/`)

Designed for zero-Python serverless deployment:
- **Pure TypeScript Tree Engine (`web/src/lib/mlEngine.ts`):** Evaluates the exported XGBoost regressor and classifier trees from `web/src/data/model_bundle.json` directly in Node.js/TypeScript. Automated tests in `tests/test_pipeline.py` verify parity (`< 0.05` AQI difference and `< 1e-3` class probability difference) against Python `joblib` models.
- **Live Ground-Station Telemetry (`/api/live` & `web/src/lib/liveStations.ts`):** Queries active WAQI monitoring stations per city (with Open-Meteo fallback), computes outlier-guarded city averages (`> 3× median` filter), supports selecting individual monitoring stations, and displays both **Indian 24h CPCB AQI** and **Phone Scale (US-EPA)** transparently.
- **Historical Backtesting & Multi-Step Forecasting (`/api/historical`, `/api/predict`):** Lets users pick past dates from `web/src/data/history_archive.json` (or Open-Meteo archive) to compare predicted vs. actual AQI, or forecast multi-day horizons using recursive seasonal climatology blending.
- **Three Interactive Tabs:** `Live Forecaster`, `City & Seasonal EDA`, and `Model Lab & Errors`.

---

## Project Structure

```text
├── AQI_Forecasting_India.ipynb         # End-to-end exploratory & modeling notebook
├── requirements.txt                    # Python dependencies
├── data/
│   ├── city_day.csv                    # Historical CPCB city data (2015–2020)
│   ├── cpcb_bulletins_2015_2026.csv    # Official CPCB Daily Bulletins (2015–2026)
│   └── india_aqi_2015_2026.csv         # Unified 89,353-row master dataset
├── src/
│   ├── aqi_pipeline.py                 # CLI orchestrator (train, evaluate, export)
│   └── aqi/
│       ├── config.py                   # CPCB breakpoints, city coords, split date
│       ├── fetch_latest.py             # Open-Meteo + CPCB bulletin ingestion
│       ├── preprocessing.py            # Imputation benchmark, leak-free cleaning
│       ├── features.py                 # 37 causal features + 2 categorical features
│       ├── modeling.py                 # TimeSeriesSplit tuning, EDA & eval plots
│       └── export_web.py               # Exports JSON model/analytics/archive bundles
├── models/                             # Saved joblib artifacts & city baselines
├── outputs/                            # CSV benchmarks, metrics_summary.json, plots/
├── tests/
│   └── test_pipeline.py                # CPCB, anti-leakage & Python-vs-TS parity tests
├── web/                                # AeroMetrix Next.js 15 + Tailwind + Recharts app
└── docs/                               # Project report & Viva preparation guide
```

---

## Setup & Usage

### 1. Python Environment & ML Pipeline
```bash
pip install -r requirements.txt

# (Optional) Refresh unified 2015–2026 dataset from Open-Meteo & CPCB Bulletins
python src/aqi/fetch_latest.py

# Run full preprocessing, training, evaluation, plotting, and web bundle export
python src/aqi_pipeline.py
```

### 2. Run Automated Tests
Verifies CPCB bucket/sub-index math, strict anti-leakage guarantees, and Python-vs-TypeScript inference parity:
```bash
pytest -v
```

### 3. Run the AeroMetrix Next.js App
```bash
cd web
npm install
npm run dev
```
Then open `http://localhost:3000`.
