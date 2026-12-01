from pathlib import Path
import sys
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from src.forecasting import load_data, data_quality, forecast_recursive, evaluate_models, TARGETS

st.set_page_config(page_title="Ferry Demand Forecasting", page_icon="⛴️", layout="wide")
st.title("⛴️ Toronto Island Ferry Ticket Demand")
st.caption("Short-term forecasting and predictive decision support | 15-minute to 2-hour horizons")

DATA_PATH = ROOT / "data.csv"
uploaded = st.sidebar.file_uploader("Use another CSV (optional)", type=["csv"])
@st.cache_data(show_spinner="Loading and validating the ferry ticket data...")
def read_data(path, uploaded_bytes=None):
    if uploaded_bytes is not None:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp.write(uploaded_bytes)
            name = tmp.name
        return load_data(name)
    return load_data(path)

try:
    df = read_data(str(DATA_PATH), uploaded.getvalue() if uploaded else None)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

quality = data_quality(df)
with st.sidebar:
    st.header("Forecast controls")
    target = st.selectbox("Forecast target", ["Sales", "Redemptions"])
    model_name = st.selectbox("Forecast model", ["Naive (last value)", "Moving Average (last 4)", "Ridge Regression", "Random Forest", "Gradient Boosting"])
    horizon_minutes = st.select_slider("Forecast horizon", options=[15, 30, 45, 60, 75, 90, 105, 120], value=60)
    years = st.selectbox("Training history", [3, 5, 10], index=1, help="Restricts training to the most recent N years to keep training practical.")
    origin_choice = st.radio("Forecast origin", ["Latest available timestamp", "Choose historical timestamp"])
    if origin_choice == "Choose historical timestamp":
        origin_date = st.date_input("Origin date", value=df.index.max().date(),
                                    min_value=df.index.min().date(), max_value=df.index.max().date())
        origin_time = st.time_input("Origin time", value=df.index.max().time())
        origin = pd.Timestamp.combine(origin_date, origin_time).floor("15min")
    else:
        origin = df.index.max()
    run = st.button("Generate forecast", type="primary", use_container_width=True)

st.info(f"Forecasts start from **{origin:%Y-%m-%d %H:%M}**. The dataset's latest observation is **{df.index.max():%Y-%m-%d %H:%M}**; forecasts are anchored to the selected data timestamp, not the current real-world time.")

tabs = st.tabs(["Forecast dashboard", "Data quality & EDA", "Model comparison", "Methodology & decisions"])
with tabs[0]:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Historical records", f"{quality['rows']:,}")
    c2.metric("Data coverage", f"{quality['coverage_pct']:.1f}%")
    c3.metric("Forecast horizon", f"{horizon_minutes} min")
    c4.metric("Forecast steps", f"{horizon_minutes//15}")
    if run or "forecast_result" not in st.session_state or st.session_state.get("last_key") != (target,model_name,horizon_minutes,str(origin),years):
        with st.spinner("Training model and generating forecast. First run may take a few minutes..."):
            try:
                fc, metrics = forecast_recursive(df, target, model_name, horizon_minutes//15, origin, max_years=years)
                st.session_state["forecast_result"] = fc
                st.session_state["forecast_metrics"] = metrics
                st.session_state["last_key"] = (target,model_name,horizon_minutes,str(origin),years)
            except Exception as exc:
                st.error(f"Forecast failed: {exc}")
                st.stop()
    fc = st.session_state["forecast_result"]
    metrics = st.session_state["forecast_metrics"]
    hist_actual = df.loc[:origin, TARGETS[target]].tail(96*7)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_actual.index, y=hist_actual.values, name="Historical actual", mode="lines", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Upper 80%"], name="Upper error band", mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Lower 80%"], name="Approx. 80% error band", mode="lines", fill="tonexty", line=dict(width=0), opacity=0.25))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["Forecast"], name="Forecast", mode="lines+markers", line=dict(width=3)))
    fig.update_layout(title=f"{target} forecast — {model_name}", xaxis_title="Timestamp", yaxis_title="Ticket count", hovermode="x unified", height=500)
    st.plotly_chart(fig, use_container_width=True)
    left,right = st.columns([1,1])
    with left:
        st.subheader("Forecast values")
        display = fc.copy()
        display.index = display.index.strftime("%Y-%m-%d %H:%M")
        display["Forecast"] = display["Forecast"].round(1)
        display["Lower 80%"] = display["Lower 80%"].round(1)
        display["Upper 80%"] = display["Upper 80%"].round(1)
        st.dataframe(display, use_container_width=True)
        st.download_button("Download forecast CSV", fc.to_csv().encode("utf-8"), file_name=f"{target.lower()}_forecast.csv", mime="text/csv")
    with right:
        st.subheader("Chronological holdout performance")
        m1,m2 = st.columns(2)
        m1.metric("MAE", f"{metrics.get('MAE', float('nan')):.2f}")
        m2.metric("RMSE", f"{metrics.get('RMSE', float('nan')):.2f}")
        m3,m4 = st.columns(2)
        m3.metric("MAPE (non-zero actuals)", f"{metrics.get('MAPE_nonzero_pct', float('nan')):.1f}%")
        m4.metric("Peak miss rate", f"{metrics.get('Peak_miss_rate_pct', float('nan')):.1f}%")
        st.caption("Metrics are one-step-ahead predictions on the last 20% of the selected training period. MAPE excludes zero actuals. The displayed uncertainty band is an approximate MAE-based error band, not a calibrated guarantee.")

with tabs[1]:
    st.subheader("Data quality")
    qcols = st.columns(4)
    qcols[0].metric("Rows after cleaning", f"{quality['rows']:,}")
    qcols[1].metric("Duplicate timestamps", f"{quality['duplicate_timestamps_after_cleaning']:,}")
    qcols[2].metric("Missing 15-min slots", f"{quality['missing_15min_slots']:,}")
    qcols[3].metric("Intervals with >15-min gap", f"{quality['gap_over_15m_count']:,}")
    st.write(f"**Coverage period:** {quality['start']} to {quality['end']}")
    st.warning("Missing time slots are not automatically interpreted as zero demand. Feature history is interpolated to provide regular lag inputs, while training labels are retained only for timestamps present in the source data.")
    chosen = st.selectbox("EDA measure", ["Sales Count", "Redemption Count"])
    daily = df[chosen].resample("D").sum(min_count=1).dropna()
    fig2 = px.line(daily, title=f"Daily {chosen} over the full dataset", labels={"value":"Tickets","Timestamp":"Date"})
    st.plotly_chart(fig2, use_container_width=True)
    by_hour = df.groupby(df.index.hour)[chosen].mean().reindex(range(24))
    fig3 = px.bar(x=by_hour.index, y=by_hour.values, labels={"x":"Hour of day","y":"Mean count"}, title=f"Average observed {chosen} by hour")
    st.plotly_chart(fig3, use_container_width=True)
    by_day = df.groupby(df.index.day_name())[chosen].mean().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    fig4 = px.bar(x=by_day.index, y=by_day.values, labels={"x":"Day of week","y":"Mean count"}, title=f"Average observed {chosen} by weekday")
    st.plotly_chart(fig4, use_container_width=True)
    st.download_button("Download cleaned source data", df.to_csv().encode("utf-8"), file_name="cleaned_ferry_data.csv", mime="text/csv")

with tabs[2]:
    st.subheader("Compare forecasting models")
    st.write("The comparison uses a chronological 80/20 split, never a random split. Training several models may take time.")
    compare_target = st.selectbox("Comparison target", ["Sales", "Redemptions"], key="compare_target")
    if st.button("Run model comparison"):
        with st.spinner("Training and evaluating models..."):
            try:
                comparison = evaluate_models(df, compare_target, max_years=years)
                st.session_state["comparison"] = comparison
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
    if "comparison" in st.session_state:
        comp = st.session_state["comparison"]
        st.dataframe(comp, use_container_width=True)
        figm = px.bar(comp, x="Model", y="MAE", title="Model comparison — lower MAE is better")
        st.plotly_chart(figm, use_container_width=True)
        st.download_button("Download model metrics", comp.to_csv(index=False).encode("utf-8"), file_name="model_comparison.csv", mime="text/csv")

with tabs[3]:
    st.subheader("How the system works")
    st.markdown("""
**Forecasting target:** either ticket sales or redemptions per 15-minute interval.

**Features:** lags at 15, 30, 60, 120 minutes and 24 hours; rolling mean, standard deviation and maximum; hour, weekday, month, day-of-year, quarter and weekend indicator.

**Models:** Ridge Regression, Random Forest, and histogram-based Gradient Boosting. A naïve baseline should also be reported in the final research paper.

**Validation:** chronological 80/20 holdout. The reported model metrics are one-step-ahead predictions, while the interactive forecast recursively predicts each future 15-minute interval. Recursive errors can accumulate at longer horizons.

**Operational interpretation:** treat high predicted demand as an alert for staff and queue monitoring, not as an automatic ferry dispatch instruction. Operators should combine forecasts with vessel capacity, weather, service schedules, safety procedures and real-time observations.

**Limitations:** no weather, holidays, ferry capacity, event calendar, or service disruption variables are included in the supplied CSV. Predictions can be less reliable during unusual events or after long periods without fresh data.
""")
    st.subheader("Suggested operational thresholds")
    st.write("Choose thresholds with ferry operators using capacity and safety rules. Do not hard-code a congestion threshold until the operational definition and available vessel capacity are confirmed.")
    st.subheader("Deployment")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.write("For Streamlit Community Cloud, upload the project repository, set `app.py` as the main file, and ensure `data.csv` is included in the repository or upload a CSV in the sidebar.")
