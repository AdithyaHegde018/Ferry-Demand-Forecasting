# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support

A reproducible Streamlit + machine-learning project using Toronto Island Ferry ticket sales and redemption data. Forecast horizons range from 15 minutes to 2 hours.

## Project contents

- `app.py` — interactive Streamlit dashboard, forecast controls, EDA, model comparison, downloads.
- `src/forecasting.py` — data cleaning, gap checks, feature engineering, model training, recursive forecasting and metrics.
- `evaluate.py` — command-line chronological evaluation of models.
- `data.csv` — the supplied dataset.
- `reports/` — exported evaluation results are written here.
- `requirements.txt` — Python dependencies.

## 1. Requirements

Recommended: Python 3.10 or 3.11 (use a version supported by all installed libraries).

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Launch the dashboard

From the project folder:

```bash
streamlit run app.py
```

The local browser tab opens automatically. If it does not, open the local URL printed by Streamlit (usually `http://localhost:8501`).

## 3. Dashboard usage

1. Select Sales or Redemptions.
2. Select Ridge Regression, Random Forest or Gradient Boosting.
3. Select a forecast horizon from 15 to 120 minutes.
4. Use the latest data timestamp or choose a historical forecast origin.
5. Click **Generate forecast**.
6. Review the forecast, approximate error band, MAE/RMSE and downloadable forecast CSV.
7. Open **Data quality & EDA** to inspect missing 15-minute slots and demand patterns.
8. Open **Model comparison** and click **Run model comparison** to train all candidate models and download metrics.

**Important:** the most recent data timestamp in the supplied CSV is not the current date. The application forecasts forward from the selected data timestamp; it does not claim to know current 2026 ferry demand.

## 4. Reproduce evaluation from the terminal

```bash
python evaluate.py
```

The script prints data quality and chronological holdout metrics and saves CSVs under `reports/`.

## 5. Data handling and methodology

- Parses and sorts timestamps; removes duplicate timestamps, keeping the last record.
- Counts missing 15-minute slots instead of assuming that all gaps mean zero demand.
- Builds a regular 15-minute feature grid. Interpolation is used only for lag/rolling input history; target labels are restricted to timestamps observed in the source data.
- Features: lags of 1, 2, 4, 8 and 96 intervals; rolling means, standard deviation and maximum; hour, minute, weekday, month, day-of-year, quarter and weekend.
- Models: naïve last-value baseline, moving-average baseline, Ridge Regression, Random Forest and HistGradientBoostingRegressor.
- Uses the first 80% of eligible rows for training and the final 20% for chronological one-step-ahead evaluation.
- Reports MAE, RMSE, MAPE on non-zero actuals, and a peak miss rate based on the 90th percentile of the holdout target.
- Future predictions are recursive, so forecast errors can compound across a 2-hour horizon.

### Interpreting uncertainty

The chart displays an approximate band based on 1.28 × holdout MAE. This is a visual planning aid, **not** a statistically calibrated 80% prediction interval. A stronger final research result should use rolling-origin validation and empirical residual quantiles by horizon, ideally with conformal calibration.

### Important limitation about the other target

Sales and redemptions are trained as separate target models. In recursive multi-step prediction, the other target is held at its latest known/interpolated value as a covariate fallback. This is a practical starter design, not a joint multi-output model. For a stronger production system, forecast both targets jointly or use two independently recursive models and feed each model's predicted path into the other.

## 6. Deployment to Streamlit Community Cloud

1. Create a GitHub repository and upload all project files, including `data.csv` if the dataset is permitted to be public.
2. Visit Streamlit Community Cloud and connect the repository.
3. Select `app.py` as the main file and deploy.
4. If the data should not be public, remove `data.csv` from the repository and use the dashboard's CSV upload option, or configure secure private storage.
5. Verify the dashboard's displayed latest timestamp, data-quality counts and forecast outputs after deployment.

Do not publish private data or API keys. This project requires no API key.

## 7. Research paper structure

1. Abstract and keywords
2. Introduction and operational problem
3. Dataset description and data-quality assessment
4. Exploratory data analysis
5. Feature engineering and forecasting methodology
6. Chronological train/test split and rolling-origin validation
7. Results: MAE, RMSE, non-zero MAPE, peak miss rate, horizon-wise errors
8. Uncertainty estimation and limitations
9. Operational recommendations for staffing and queue monitoring
10. Conclusion and future work

Do not report invented model accuracy. Run the evaluation and insert the measured results from `reports/`.

## 8. Recommended improvements for a final/production version

- Add a seasonal-naïve baseline and benchmark against all ML models.
- Implement rolling-origin evaluation at 15m, 30m, 1h and 2h.
- Estimate calibrated prediction intervals per horizon.
- Add weather, public holidays, special events, vessel capacity, operating hours and service-disruption data if permitted.
- Consider seasonal models (SARIMAX/Prophet) only after validating their runtime and performance on this dataset.
- Add demand-spike alert thresholds approved by ferry operations staff.
- Monitor model drift and retrain on a defined schedule when new data becomes available.
