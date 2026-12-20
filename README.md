# Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support

A reproducible machine learning and business intelligence project using historical Toronto Island Ferry ticket sales and redemption data to forecast demand over 15–120-minute horizons and support operational planning.

## Project Overview

The project analyzes historical demand patterns, evaluates forecasting models, and presents predictive insights through interactive Streamlit and Power BI dashboards.

## Key Features

- Ticket sales and redemption forecasting
- Forecast horizons from 15 minutes to 2 hours
- Data cleaning, exploratory data analysis (EDA), and missing interval assessment
- Chronological model evaluation and comparison
- Recursive forecasting with approximate uncertainty bands
- Downloadable forecast results and evaluation metrics
- Power BI visualizations of historical demand and forecast results

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, SciPy |
| Interactive application | Streamlit |
| Visualization | Plotly, Power BI |
| Version control | Git, GitHub |

## Project Structure

```text
Ferry-Demand-Forecasting/
├── app.py
├── evaluate.py
├── data.csv
├── requirements.txt
├── README.md
├── src/
│   └── forecasting.py
└── reports/
```

| File / Directory | Description |
|---|---|
| `app.py` | Interactive dashboard, forecast controls, EDA, model comparison, and downloads |
| `src/forecasting.py` | Cleaning, gap checks, feature engineering, training, recursive forecasting, and metrics |
| `evaluate.py` | Command-line chronological model evaluation |
| `data.csv` | Supplied historical dataset |
| `reports/` | Exported evaluation results |
| `requirements.txt` | Python dependencies |

## Dataset

The Toronto Island Ferry dataset includes timestamps, ticket sales counts, and redemption counts. Missing 15-minute intervals are assessed explicitly rather than automatically interpreted as zero demand.

## Installation and Setup

Python 3.10 or 3.11 is recommended, subject to dependency compatibility.

### Clone the Repository

```bash
git clone https://github.com/AdithyaHegde018/Ferry-Demand-Forecasting.git
cd Ferry-Demand-Forecasting
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is restricted, use the virtual environment's Python directly, where permitted by your organization's security policy:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Windows Application Control blocks a compiled dependency, consult the administrator rather than disabling security controls.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) if the browser does not open automatically.

### Dashboard Usage

1. Select Sales or Redemptions as the forecasting target.
2. Choose Ridge Regression, Random Forest, or Gradient Boosting.
3. Select a forecast horizon between 15 and 120 minutes.
4. Use the latest dataset timestamp or select a historical forecast origin.
5. Click **Generate forecast**.
6. Review forecast values, approximate uncertainty bands, MAE, RMSE, and downloadable CSV results.
7. Explore **Data quality & EDA** for missing intervals and historical demand patterns.
8. Use **Model comparison** to train and compare candidate models and download metrics.

> **Note:** Forecasts originate from the selected historical dataset timestamp. They are not live predictions of current ferry demand.

## Power BI Dashboard

The Power BI dashboard complements the forecasting application with business intelligence visualizations:

- Historical records, data coverage, and forecast horizon KPI cards
- Forecast values table
- Mean ticket count by day of week
- Mean redemption count by day number
- Hour-of-day demand analysis

These visuals help identify historical demand patterns and periods of higher activity. Mean counts represent recorded observations rather than complete daily or hourly totals.

## Forecasting Methodology

### Data Preparation and Feature Engineering

- Parse and sort timestamps; remove duplicate timestamps, keeping the last record.
- Count missing 15-minute slots without assuming zero demand.
- Build a regular 15-minute feature grid. Interpolation is used for lag and rolling input history; target labels are restricted to observed timestamps.
- Generate lag features for 1, 2, 4, 8, and 96 intervals.
- Calculate rolling means, standard deviations, and maxima.
- Extract calendar features: hour, minute, weekday, month, day of year, quarter, and weekend.

### Forecasting Models

| Model | Role |
|---|---|
| Naive last-value | Baseline |
| Moving average | Baseline |
| Ridge Regression | Regularized regression |
| Random Forest Regressor | Ensemble regression |
| HistGradientBoostingRegressor | Gradient boosting regression |

### Model Evaluation

The first 80% of eligible observations are used for training and the final 20% for chronological one-step-ahead evaluation.

Metrics:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **MAPE:** Mean Absolute Percentage Error on non-zero actuals
- **Peak miss rate:** Based on the 90th percentile of the holdout target

Run the evaluation from the project directory:

```bash
python evaluate.py
```

The script prints data-quality and holdout metrics and exports CSV results to `reports/`. Report only measured results; no unverified accuracy figures are provided here.

## Limitations and Uncertainty

- Recursive forecasts can accumulate errors over longer horizons.
- One-step holdout metrics do not establish multi-step forecast accuracy.
- The approximate uncertainty band uses 1.28 × holdout MAE. It is a visual planning aid, not a calibrated 80% prediction interval.
- Sales and redemptions are modeled separately. During recursive forecasting, the other target is held at its latest known or interpolated value as a covariate fallback.
- Missing observations are not assumed to represent zero demand.
- Predictions depend on historical data availability and are not live demand estimates.

## Deployment on Streamlit Community Cloud

1. Upload the project files to GitHub, including `data.csv` only if public redistribution is permitted.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect the GitHub repository and select `app.py` as the entry point.
4. Deploy and verify timestamps, data-quality counts, and forecast outputs.
5. If data cannot be public, use the application's CSV upload option or secure private storage.

The project requires no API key. Do not publish private data or credentials.

## Research Paper Outline

1. Abstract and keywords
2. Introduction and operational problem
3. Dataset description and data-quality assessment
4. Exploratory data analysis
5. Feature engineering and forecasting methodology
6. Chronological train/test split and rolling-origin validation
7. Results and horizon-wise forecast errors
8. Uncertainty estimation and limitations
9. Operational recommendations for staffing and queue monitoring
10. Conclusion and future work

Rolling-origin and horizon-wise validation are proposed extensions, not established results of the current implementation.

## Future Improvements

- Add a seasonal-naive baseline.
- Implement rolling-origin evaluation at 15, 30, 60, and 120 minutes.
- Calibrate prediction intervals using horizon-specific residual quantiles or conformal methods.
- Explore joint forecasting of sales and redemptions.
- Incorporate weather, holidays, events, vessel capacity, operating hours, and service disruptions where permitted.
- Evaluate seasonal models such as SARIMAX and Prophet.
- Introduce demand-spike alerts approved by operations staff.
- Monitor model drift and retrain as new data becomes available.

## Author

**Adithya Hegde**

[GitHub](https://github.com/AdithyaHegde018) | [LinkedIn](https://www.linkedin.com/in/adithyahegde018/)

