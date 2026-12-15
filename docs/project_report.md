# BTech (CSE-AIML) Project Report Outline

**Project Title:** Air Quality Index (AQI) Forecasting for Indian Cities Using Machine Learning

---

## Chapter 1: Abstract
Air pollution is a critical public health hazard across Indian urban centers. This project builds an end-to-end machine learning pipeline and production web application (**AeroMetrix**) to forecast **next-day Air Quality Index (`AQI(T)`)** and classify **CPCB AQI severity categories** (`Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, `Severe`) across 26 Indian cities using a unified **2015–2026** dataset (`89,353` daily records combining historical CPCB `city_day.csv`, `77,121` official CPCB Daily Bulletin ground-truth records `2015–2026-10`, and 24h-mean Open-Meteo CAMS telemetry through `2026-12-13`). Using `37` strictly causal numerical features (`<= T-1` lags, rolling stats, EWMA trajectories, day-over-day momentum, pollutant ratios, CPCB `T-1` sub-index proxy, and expanding city baselines) plus city/season indicators, a chronological split (`< 2025-07-01` train / `>= 2025-07-01` test), and `TimeSeriesSplit` hyperparameter tuning across six algorithms, **XGBoost** achieved the best regression accuracy (`MAE = 17.033`, `RMSE = 26.573`, `R² = 0.8238`) and 6-class accuracy (`75.70%`, `Weighted F1 = 0.7567`) on `13,806` unseen `2025–2026` test days. For deployment, the trained tree ensembles are exported into a compact JSON bundle evaluated in pure TypeScript alongside live Open-Meteo 24h-mean telemetry on Vercel.

## Chapter 2: Introduction
- **Motivation & Problem Statement:** Health burden of particulate matter (`PM2.5`, `PM10`) and gaseous pollutants across Indian cities; need for leak-free 24-hour ahead forecasting rather than retrospective CPCB formula lookup.
- **Objectives:**
  1. Unify multi-year historical CPCB data (`city_day.csv` + official CPCB Daily AQI Bulletins) with recent 2022–2026 Open-Meteo 24h-mean telemetry on the official CPCB `0–500` AQI scale.
  2. Benchmark missing-value imputation strategies (`Linear Interpolation` vs. `Forward-Fill`).
  3. Engineer strictly causal temporal features and compare 6 ML algorithms under chronological validation.
  4. Deploy a live interactive Next.js + Vercel web application synced with real-time city air quality feeds and historical archive backtesting.

## Chapter 3: Literature Review
- Survey of peer-reviewed/preprint studies (2020–2025) across *Heliyon*, *Springer / Environ. Monit. Assess.*, *MDPI Atmosphere*, *Chemosphere*, *Scientific Reports*, *Discover Geoscience*, and *arXiv*.
- **Research Gap Addressed:** Eliminating temporal data leakage (random splits) and same-day CPCB formula leakage by benchmarking true next-day forecasting across 26 Indian cities on official CPCB ground-truth bulletins through `2026`.

## Chapter 4: Methodology
1. **Dataset (`data/india_aqi_2015_2026.csv`):** `89,353` daily rows × `16` columns (`2015-01-01` to `2026-12-13`) across 26 cities, grounded on official CPCB `0–500` bulletins (`2015–2026-10-25`) and 24h-mean Open-Meteo telemetry.
2. **Preprocessing (`src/aqi/preprocessing.py`):** Leak-free interior training linear interpolation (`MAE = 6.000`, `RMSE = 17.827` vs. forward-fill `MAE = 8.090`, `RMSE = 24.028` on 15%-masked values), causal test forward-fill (`limit=14`), no static backfill across multi-year bulletin-only windows (`2020-07..2022-08`), and `[0, train 99.8th percentile]` input clipping.
3. **Feature Engineering (`src/aqi/features.py`):** `37` numeric + `2` categorical features (`City`, `Season`), strictly `<= T-1` plus target calendar attributes (`AQI_lag_1/2/3/7`, `AQI_ewm_3`, `AQI_ewm_7`, rolling stats, momentum diffs, `PM_ratio`, expanding city mean, `AQI_cpcb_prev1`, and `_prev1` pollutants).
4. **Chronological Split & Tuning:** `Train (< 2025-07-01): 50,826 rows` | `Test (>= 2025-07-01): 13,806 rows`, tuned via `TimeSeriesSplit`.

## Chapter 5: Results and Discussion
- **Regression Results (`n = 13,806` test rows, Jul 2025 – Dec 2026):**
  - **XGBoost:** `MAE = 17.033`, `RMSE = 26.573`, `R² = 0.8238`
  - **Random Forest:** `MAE = 17.054`, `RMSE = 26.817`, `R² = 0.8206`
  - **Linear Regression:** `MAE = 17.453`, `RMSE = 27.140`, `R² = 0.8162`
  - **SVR (SVM):** `MAE = 17.430`, `RMSE = 27.218`, `R² = 0.8152`
  - **Decision Tree:** `MAE = 18.170`, `RMSE = 28.638`, `R² = 0.7954`
  - **KNN:** `MAE = 19.352`, `RMSE = 28.660`, `R² = 0.7951`
- **Classification Results (`6 AQI_Bucket` classes):**
  - **XGBoost:** `Accuracy = 75.70%`, `Weighted F1 = 0.7567`, `Macro F1 = 0.6417`
  - **Random Forest:** `Accuracy = 75.61%`, `Weighted F1 = 0.7550`, `Macro F1 = 0.6022`
  - **Decision Tree:** `Accuracy = 74.24%`, `Weighted F1 = 0.7416`, `Macro F1 = 0.6431`
  - **Logistic Regression:** `Accuracy = 73.52%`, `Weighted F1 = 0.7334`, `Macro F1 = 0.5556`
  - **SVC (SVM):** `Accuracy = 71.91%`, `Weighted F1 = 0.7179`, `Macro F1 = 0.5902`
  - **KNN:** `Accuracy = 69.53%`, `Weighted F1 = 0.6941`, `Macro F1 = 0.5433`
- **Top Features & Error Analysis:** `AQI_lag_1` (`0.398`), `AQI_ewm_3` (`0.350`), `AQI_ewm_7` (`0.081`), `AQI_roll_mean_3` (`0.036`), `AQI_cpcb_prev1` (`0.017`). NCR winter inversion hubs (Gurugram `RMSE = 50.64`, Delhi `RMSE = 41.45`; Winter `RMSE = 31.42` vs. Monsoon `21.33`) remain the primary challenge without wind/mixing-height forecasts.

## Chapter 6: Conclusion & Future Scope
- **Conclusion:** Delivered a modular, test-verified ML forecasting pipeline (`XGBoost R² = 0.8238`, `RMSE = 26.573` on 2025–2026 official CPCB evaluation) and a live Next.js web application deployed on Vercel.
- **Future Scope:** Incorporate meteorological forecasts (wind vectors, boundary-layer height, humidity), NASA VIIRS fire counts, and spatio-temporal Graph Neural Networks.
