from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

TARGETS = {"Sales": "Sales Count", "Redemptions": "Redemption Count"}
FREQ = "15min"

def load_data(path="data.csv"):
    df = pd.read_csv(path)
    required = {"Timestamp", "Sales Count", "Redemption Count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in ["Sales Count", "Redemption Count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    df = df.drop_duplicates(subset=["Timestamp"], keep="last").set_index("Timestamp")
    df = df[["Sales Count", "Redemption Count"]].sort_index()
    return df

def data_quality(df):
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=FREQ)
    missing_intervals = len(full_idx.difference(df.index))
    gaps = df.index.to_series().diff()
    return {
        "rows": int(len(df)),
        "start": df.index.min(),
        "end": df.index.max(),
        "duplicate_timestamps_after_cleaning": int(df.index.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "expected_15min_slots": int(len(full_idx)),
        "missing_15min_slots": int(missing_intervals),
        "coverage_pct": float(100 * len(df.index.intersection(full_idx)) / max(len(full_idx), 1)),
        "gap_over_15m_count": int((gaps > pd.Timedelta(minutes=15)).sum()),
    }

def regularize(df):
    """Create a 15-minute grid. Interpolate input history for feature continuity,
    but retain an observed-mask so synthetic values are never treated as target labels."""
    idx = pd.date_range(df.index.min(), df.index.max(), freq=FREQ)
    grid = df.reindex(idx)
    observed = grid.notna()
    # Interpolate covariate history only; the observed mask is used to select real targets.
    features_history = grid.interpolate(method="time", limit_direction="both")
    return features_history, observed

def make_features(history):
    out = pd.DataFrame(index=history.index)
    for target in ["Sales Count", "Redemption Count"]:
        s = history[target]
        for lag in [1, 2, 4, 8, 96]:
            out[f"{target}_lag_{lag}"] = s.shift(lag)
        out[f"{target}_roll_mean_4"] = s.shift(1).rolling(4).mean()
        out[f"{target}_roll_mean_8"] = s.shift(1).rolling(8).mean()
        out[f"{target}_roll_std_8"] = s.shift(1).rolling(8).std()
        out[f"{target}_roll_max_8"] = s.shift(1).rolling(8).max()
    idx = out.index
    out["hour"] = idx.hour
    out["minute"] = idx.minute
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    out["quarter"] = idx.quarter
    return out

def build_training(df, target_name):
    history, observed = regularize(df)
    features = make_features(history)
    target_col = TARGETS[target_name]
    # Only observed source records can be labels; missing time slots are not converted to zero.
    label_mask = observed[target_col] & df.reindex(history.index)[target_col].notna()
    data = features.copy()
    data["y"] = df.reindex(history.index)[target_col]
    data = data.loc[label_mask[target_col] if isinstance(label_mask, pd.DataFrame) else label_mask]
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return history, features, data.drop(columns="y"), data["y"], data.index

def make_model(model_name):
    if model_name in ["Naive (last value)", "Moving Average (last 4)"]:
        return None
    if model_name == "Ridge Regression":
        return Ridge(alpha=1.0)
    if model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=3,
                                    max_features=0.8, n_jobs=-1, random_state=42)
    if model_name == "Gradient Boosting":
        return HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08,
                                             max_leaf_nodes=31, l2_regularization=1.0,
                                             random_state=42)
    raise ValueError(f"Unsupported model: {model_name}")

def train_model(df, target_name, model_name, max_years=5):
    history, features, X, y, idx = build_training(df, target_name)
    if max_years:
        cutoff = idx.max() - pd.DateOffset(years=max_years)
        keep = idx >= cutoff
        X, y, idx = X.loc[keep], y.loc[keep], idx[keep]
    if len(X) < 100:
        raise ValueError("Not enough valid training rows after feature engineering.")
    split = max(int(len(X) * 0.8), 1)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = make_model(model_name)
    if model is not None:
        model.fit(X_train, y_train)
        pred = np.maximum(0, model.predict(X_test)) if len(X_test) else np.array([])
    else:
        col = TARGETS[target_name]
        if model_name == "Naive (last value)":
            pred = np.maximum(0, X_test[f"{col}_lag_1"].to_numpy())
        else:
            pred = np.maximum(0, X_test[f"{col}_roll_mean_4"].to_numpy())

    metrics = {}
    if len(y_test):
        mae = mean_absolute_error(y_test, pred)
        rmse = mean_squared_error(y_test, pred) ** 0.5
        nonzero = np.asarray(y_test) != 0
        mape = (np.mean(np.abs((np.asarray(y_test)[nonzero] - pred[nonzero]) /
                               np.asarray(y_test)[nonzero])) * 100) if nonzero.any() else np.nan
        actual_arr = np.asarray(y_test)
        peak_threshold = np.quantile(actual_arr, 0.90)
        peak = actual_arr >= peak_threshold
        peak_miss = np.mean(pred[peak] < peak_threshold) * 100 if peak.any() else np.nan
        metrics = {"MAE": float(mae), "RMSE": float(rmse), "MAPE_nonzero_pct": float(mape),
                   "Peak_miss_rate_pct": float(peak_miss), "train_rows": int(len(X_train)),
                   "test_rows": int(len(X_test)), "test_start": str(X_test.index.min()),
                   "test_end": str(X_test.index.max())}
    return model, metrics, history, features, X.columns.tolist()

def forecast_recursive(df, target_name, model_name, horizon_steps=8, origin=None, max_years=5):
    """Forecast each 15-minute step from an observed historical origin."""
    model, metrics, history, _, feature_cols = train_model(df, target_name, model_name, max_years=max_years)
    if origin is None:
        origin = df.index.max()
    origin = pd.Timestamp(origin)
    if origin not in history.index:
        origin = history.index[history.index <= origin][-1]
    hist = history.loc[:origin].copy()
    if hist.empty:
        raise ValueError("Selected forecast origin is earlier than available data.")
    # Require enough usable recent context; regularized history is interpolated only for inputs.
    future_rows = []
    for step in range(1, horizon_steps + 1):
        next_ts = hist.index[-1] + pd.Timedelta(minutes=15)
        feat = make_features(hist).iloc[[-1]].copy()
        # make_features(hist).iloc[-1] corresponds to the last history timestamp; compute next-time
        # temporal fields and lag values directly using a temporary row at the forecast timestamp.
        extended = hist.copy()
        extended.loc[next_ts] = [np.nan, np.nan]
        all_features = make_features(extended)
        x_next = all_features.loc[[next_ts], feature_cols].replace([np.inf, -np.inf], np.nan)
        if x_next.isna().any(axis=None):
            x_next = x_next.fillna(0)
        target_col = TARGETS[target_name]
        if model_name == "Naive (last value)":
            yhat = max(0.0, float(x_next[f"{target_col}_lag_1"].iloc[0]))
        elif model_name == "Moving Average (last 4)":
            yhat = max(0.0, float(x_next[f"{target_col}_roll_mean_4"].iloc[0]))
        else:
            yhat = max(0.0, float(model.predict(x_next)[0]))
        # Keep fractional model predictions in charts; counts can be rounded for operational display.
        row = {"Timestamp": next_ts, "Forecast": yhat, "Step": step}
        future_rows.append(row)
        target_col = TARGETS[target_name]
        other_col = TARGETS["Redemptions" if target_name == "Sales" else "Sales"]
        # Predict the requested target. The other target uses its latest available value as a
        # conservative covariate fallback, since separate target models are trained.
        new = {c: np.nan for c in hist.columns}
        new[target_col] = yhat
        new[other_col] = float(hist[other_col].iloc[-1])
        hist.loc[next_ts] = [new[c] for c in hist.columns]
    result = pd.DataFrame(future_rows).set_index("Timestamp")
    # Empirical residual intervals from the chronological holdout, approximated as a constant band.
    # These are nominal error bands, not guaranteed probabilistic coverage.
    residual_scale = metrics.get("MAE", 0.0)
    result["Lower 80%"] = np.maximum(0, result["Forecast"] - 1.28 * residual_scale)
    result["Upper 80%"] = result["Forecast"] + 1.28 * residual_scale
    return result, metrics

def evaluate_models(df, target_name, max_years=5):
    rows = []
    for name in ["Naive (last value)", "Moving Average (last 4)", "Ridge Regression", "Random Forest", "Gradient Boosting"]:
        _, metrics, *_ = train_model(df, target_name, name, max_years=max_years)
        rows.append({"Model": name, **metrics})
    return pd.DataFrame(rows)
