# AeroMetrix: India AQI Forecasting

AeroMetrix is a Next.js dashboard and Python machine-learning project for exploring and forecasting the Central Pollution Control Board (CPCB) Air Quality Index across 26 Indian cities.

- **Web app:** [https://web-phi-sand-st0xpwdzt2.vercel.app/](https://web-phi-sand-st0xpwdzt2.vercel.app/)
- **Repository:** [github.com/Utkarsh07UT/Machine-learning-project](https://github.com/Utkarsh07UT/Machine-learning-project)

The app includes a live forecaster, city and seasonal analytics, and model evaluation views. Forecasts use past AQI and pollutant features. A historical date can be selected to backtest the forecast against available AQI records.

## Data and interpretation

The project combines several kinds of data; they should not be read as equally direct measurements:

- Historical CPCB city data and CPCB daily AQI bulletins provide recorded AQI values where available.
- Open-Meteo CAMS supplies modeled pollutant estimates for recent dates. AQI computed from those estimates is not an official ground observation.
- WAQI supplies current station readings for the live view. The app converts station readings to its displayed CPCB-scale estimate and provides an Open-Meteo fallback when station data is unavailable.
- Some city/date combinations have no recorded AQI. The app may show a seasonal-climatology fallback for those dates; this is an estimate and is not historical ground truth.

The current archive includes data through **2026-12-13**. The upstream CPCB bulletin file currently ends on **2026-10-25**; later archive AQI values derived from CAMS should be treated as estimates. Historical backtests only display an AQI as an actual when the archive record is within the official observation coverage. Missing calendar days are respected when building date lags.

### Cities

Ahmedabad, Aizawl, Amaravati, Amritsar, Bengaluru, Bhopal, Brajrajnagar, Chandigarh, Chennai, Coimbatore, Delhi, Ernakulam, Gurugram, Guwahati, Hyderabad, Jaipur, Jorapokhar, Kochi, Kolkata, Lucknow, Mumbai, Patna, Shillong, Talcher, Thiruvananthapuram, and Visakhapatnam.

## Repository layout

```text
.
├── data/                       # Source and unified datasets
├── docs/                       # Project report and presentation notes
├── models/                     # Trained model artifacts
├── outputs/                    # Metrics, tables, and plots
├── src/aqi/                    # Data, features, training, and web export
├── tests/                      # Python pipeline checks
├── web/                        # Next.js application and API routes
└── AQI_Forecasting_India.ipynb  # Exploratory notebook
```

The web application is under `web/`. Its main routes are `/api/live`, `/api/historical`, and `/api/predict`. Model and archive JSON bundles are committed under `web/src/data/`, so the deployed app does not need Python at runtime.

## Run the web app locally

Requirements: Node.js 20 or newer and npm.

```bash
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

To make a production build:

```bash
cd web
npm run build
npm start
```

## Run the Python pipeline

Requirements: Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/aqi_pipeline.py
```

`src/aqi_pipeline.py` runs preprocessing, model training/evaluation, and export of the web bundles. Refreshing source data is a separate operation and may require network access:

```bash
python src/aqi/fetch_latest.py
```

## Deploy on Vercel

The Next.js project root is `web/`. Configure the Vercel project to use that root directory and the standard Next.js build command (`npm run build`). `web/.vercel/project.json` shows this local checkout is linked to a Vercel project; it does not establish whether GitHub automatic deployments are enabled. The repo's `.gitignore` excludes `.vercel/` and its project identifiers.

## Notes

- AQI follows the Indian CPCB 0–500 scale and six CPCB categories.
- The model estimates a target date from prior observations and calendar context. It is a forecasting aid, not an official CPCB report.
- Live station access depends on external WAQI and Open-Meteo services and can fall back when unavailable.
