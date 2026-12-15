# VayuCast: Easy Guide on How This Project Works & Viva Preparation

*(Simple, plain-English walkthrough anchored strictly to our implemented code, dataset, and measured results.)*

---

## Part 1: How the Project Works (In 6 Simple Steps)

### Step 1: Collecting & Unifying Real Indian Data (`2015–2026`)
* **Problem with Kaggle alone:** The classic Kaggle `city_day.csv` file stops in July 2020.
* **What we built (`src/aqi/fetch_latest.py`):** We combined three real sources into `data/india_aqi_2015_2026.csv` (**89,353 daily rows across 26 Indian cities**):
  1. Historical CPCB station data (`city_day.csv`, 2015–2020).
  2. **77,121 official CPCB Daily National AQI Bulletins** (through Oct 2026).
  3. **Open-Meteo CAMS 24-hour mean** air-quality telemetry (2022–Dec 2026).
* **Key bug we avoided:** Initially taking afternoon 8-hour peak `O3` from weather models inflated clean coastal cities cleanly above `PM2.5`. Switching to **24-hour daily means** matched official CPCB physics.

### Step 2: Honest Missing-Value Cleaning (`src/aqi/preprocessing.py`)
* We tested **Linear Interpolation** vs. **Forward-Fill** by masking 15% of known training values.
* **Linear Interpolation won easily:** Overall **RMSE = 17.827** (`MAE = 6.000`) vs. Forward-Fill **RMSE = 24.028** (`MAE = 8.090`).
* **Anti-leakage rule:** Only training rows (`< 2025-07-01`) use centered linear interpolation (`limit=14`). Test rows (`>= 2025-07-01`) use strictly causal forward-fill (`ffill`), and multi-year bulletin-only periods aren't corrupted with flat medians. Target `AQI` is **never clipped**, while outlier input spikes are capped at the training 99.8th percentile.

### Step 3: Leak-Free Feature Engineering (`src/aqi/features.py`)
* Instead of predicting today's AQI from today's pollutants (which just memorizes the CPCB formula!), our model forecasts **day `T`** using **yesterday (`T−1`) and older (`<= T−1`)** data plus known calendar info of `T`:
  * **37 numeric + 2 categorical features (`City`, `Season`):** `AQI_lag_1/2/3/7`, `AQI_ewm_3/7`, 3-day & 7-day rolling mean/min/max/std, day-over-day momentum diffs (`AQI_diff_1`, `PM25_diff_1`), `PM_ratio`, expanding city mean, `AQI_cpcb_prev1`, and `Month` / `DayOfWeek` / `IsWeekend` / cyclic `Month_sin`/`cos`.

### Step 4: Chronological Split & 6 ML Models (`src/aqi/modeling.py`)
* **Strict Out-of-Time Split:** Training before `2025-07-01` (**50,826 rows**) and Testing from `2025-07-01` onward (**13,806 unseen rows**).
* **Tuning:** `TimeSeriesSplit` cross-validation (never random K-Fold).
* **Strictly the 6 Models Compared:**
  * **XGBoost (Winner):** `MSE = 706.124`, `RMSE = 26.573`, `MAE = 17.033`, `R² = 0.8238` | Classifier: **75.70% CV Acc** (`75.87%` top trial, `Weighted F1 = 0.7567`, `ROC-AUC = 0.915`).
  * **Random Forest:** `MSE = 719.152`, `RMSE = 26.817`, `MAE = 17.054`, `R² = 0.8206` | Acc `75.61%` CV (`75.73%` trial, `AUC = 0.914`).
  * **Linear / Logistic Regression:** Reg `RMSE = 27.140`, `R² = 0.8162` | Clf `73.52%` CV (`73.71%` trial, `AUC = 0.901`).
  * **SVM (`SVR` / `SVC` RBF, latest 15k slice):** Reg `RMSE = 27.218`, `R² = 0.8152` | Clf `71.91%` CV (`73.68%` trial, `AUC = 0.876`).
  * **Decision Tree:** Reg `RMSE = 28.638`, `R² = 0.7954` | Clf `74.24%` (`Macro F1 = 0.6431`, `AUC = 0.898`).
  * **KNN:** Reg `RMSE = 28.660`, `R² = 0.7951` | Clf `69.53%` CV (`70.01%` trial, `AUC = 0.876`).

### Step 5: Zero-Python Deployment on Vercel (`export_web.py` + `mlEngine.ts`)
* Vercel serverless functions stay super lightweight because we exported the trained XGBoost regression (350 trees) and 6-class classifier (1,080 trees) to `web/src/data/model_bundle.json`.
* `web/src/lib/mlEngine.ts` evaluates those exact decision trees in pure TypeScript (~15–25 ms) and passes an automated parity test (`tests/test_pipeline.py`) confirming `< 0.05` AQI difference vs. Python!

### Step 6: Live WAQI Ground Monitors, City Average, Selectable Stations & Read-Only Telemetry
* **Why Phone AQI != Indian CPCB AQI:** Phones show *1-hour US-EPA* (e.g., Delhi ~201), while India's CPCB reports a *24-hour average* on steeper PM2.5/PM10 breakpoints.
* **How `/api/live` solves it (`web/src/lib/liveStations.ts`):**
  * Pulls all active WAQI stations in the city (e.g., **29 stations in Delhi**, **14 in Mumbai**).
  * Defaults to **City Average** (`cityObservedAqi`, arithmetic mean with `> 3x median` outlier guard) and applies IST 24h diurnal scaling + historical `PM10/PM2.5` co-dominance (`PM10 >= 1.15 x PM2.5`).
  * Lets you **select any individual station** (`?stationId=`) while keeping **Live Observed (City Avg)** visible, locks all live pollutants as **read-only meters** (no accidental toggling), and anchors dates to today's IST date (`2026-12-15`) with real historical backtesting for earlier dates.

---

## Part 2: High-Yield Viva Q&A (Short, Crisp Answers)

1. **Q: What problem does your project solve, and how is it different from a CPCB AQI calculator?**  
   **A:** Calculating AQI from *today's* pollutants is just a formula lookup (`AQI_cpcb`). Our ML models predict **future AQI on day `T`** using only **past conditions (`<= T−1`)** and calendar/seasonal patterns—no day-`T` ground pollutants are given to the model.

2. **Q: Why did you use a chronological split (`2025-07-01`) instead of `train_test_split(..., shuffle=True)`?**  
   **A:** Daily AQI is time-series data. Random shuffling leaks adjacent days from the same pollution episode into both train and test sets, artificially inflating accuracy. Splitting before and after `2025-07-01` tests true out-of-time generalization.

3. **Q: Why did you choose Linear Interpolation over Forward-Fill?**  
   **A:** On a controlled 15%-mask benchmark inside the training split, Linear Interpolation achieved an overall RMSE of **17.827** (`MAE = 6.000`) compared to **24.028** (`MAE = 8.090`) for Forward-Fill.

4. **Q: How did you prevent data leakage during preprocessing and feature engineering?**  
   **A:** Imputation parameters, 99.8th-percentile caps, and `StandardScaler` fit strictly on `< 2025-07-01`. Test rows only forward-fill (`ffill`), and all rolling/EWMA/expanding averages use `.shift(1)` so day `T` never sees itself. `tests/test_pipeline.py` automatically tests this.

5. **Q: Why did XGBoost outperform Linear Regression, KNN, and SVM?**  
   **A:** Pollution responds non-linearly to threshold events (winter boundary-layer trapping + PM buildup). Gradient boosted trees capture interactions between `AQI_lag_1`, `AQI_ewm_3`, `PM_ratio`, and `City` cleanly (`R² = 0.8238`, `MSE = 706.124`), whereas KNN suffers from curse of dimensionality across 67 features (`R² = 0.7951`).

6. **Q: Which features mattered the most?**  
   **A:** `AQI_lag_1` (39.8%), `AQI_ewm_3` (35.0%), `AQI_ewm_7` (8.1%), `AQI_roll_mean_3` (3.6%), and `AQI_cpcb_prev1` (1.7%)—reflecting persistence combined with short-term momentum.

7. **Q: Where do the models struggle or make larger errors, and why?**  
   **A:** Errors rise in **Winter (`RMSE = 31.419`)** and **Post-Monsoon (`31.284`)**—especially in NCR cities (**Gurugram RMSE = 50.639, Delhi RMSE = 41.449**; severe days `> 400` have `MAE = 64.798`)—because external shocks like sudden calm winds, thermal inversions, stubble fires, or Diwali fireworks aren't present in pollutant lags alone.

8. **Q: Why does Classification (`75.7%`) still have `ROC-AUC = 0.915`?**  
   **A:** In our 6x6 confusion matrix, almost all errors lie directly adjacent to the diagonal (e.g., `Moderate` at AQI 198 predicted as `Poor` at 203). So class probability ranking stays very sharp (`AUC = 0.915`).

9. **Q: Why does your live app show both `Live Observed (City Avg)` and `Phone Scale (US-EPA)`?**  
   **A:** Mobile weather apps use hourly **US-EPA AQI**, while India uses **24-hour CPCB breakpoints**. Showing the arithmetic city average across active stations alongside the US-EPA value (and letting users inspect any single station) explains any apparent difference transparently.

10. **Q: How does the Next.js app run XGBoost on Vercel without a Python backend?**  
    **A:** `export_web.py` exports the trained XGBoost trees and preprocessing statistics into `model_bundle.json`, and `mlEngine.ts` evaluates those exact tree splits in pure TypeScript with sub-25 ms API response times and verified parity (`< 0.05` AQI difference vs. Python).
