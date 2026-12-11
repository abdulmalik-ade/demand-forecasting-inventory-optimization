import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
from scipy.stats import norm

st.set_page_config(
    layout="wide",
    page_title="Demand Forecasting & Inventory Optimization"
)

ARTIFACTS_DIR = "model_artifacts"
LAGS = [1, 7, 14, 28, 30, 365]
WINDOWS = [7, 14, 28, 30]
MAX_LOOKBACK = 400


def add_features_for_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute calendar, lag, and leak-free rolling features on a sorted single store-item series."""
    out = df.sort_values("date").copy()
    dt = out["date"].dt

    out["year"] = dt.year
    out["month"] = dt.month
    out["quarter"] = dt.quarter
    iso_week = dt.isocalendar().week.astype(int)
    out["week"] = iso_week
    out["day"] = dt.day
    out["day_of_week"] = dt.dayofweek
    out["day_of_year"] = dt.dayofyear
    out["week_of_year"] = iso_week
    out["is_weekend"] = (dt.dayofweek >= 5).astype(int)

    for lag in LAGS:
        out[f"sales_lag_{lag}"] = out["sales"].shift(lag)

    shifted_sales = out["sales"].shift(1)
    for win in WINDOWS:
        out[f"rolling_mean_{win}"] = shifted_sales.rolling(window=win, min_periods=1).mean()
        out[f"rolling_std_{win}"] = shifted_sales.rolling(window=win, min_periods=1).std().fillna(0.0)

    return out


@st.cache_resource(show_spinner=False)
def load_artifacts():
    try:
        model = joblib.load(f"{ARTIFACTS_DIR}/model.pkl")

        with open(f"{ARTIFACTS_DIR}/feature_config.json", "r") as f:
            feature_cols = json.load(f)["feature_columns"]

        with open(f"{ARTIFACTS_DIR}/inventory_config.json", "r") as f:
            inventory_config = json.load(f)

        with open(f"{ARTIFACTS_DIR}/metadata.json", "r") as f:
            metadata = json.load(f)

        data_file = "train_data_for_dashboard.csv"
        try:
            hist_df = pd.read_csv(data_file)
        except FileNotFoundError:
            hist_df = pd.read_csv("train.csv")

        hist_df["date"] = pd.to_datetime(hist_df["date"])
        hist_df["store"] = pd.to_numeric(hist_df["store"], errors="coerce").fillna(0).astype(int)
        hist_df["item"] = pd.to_numeric(hist_df["item"], errors="coerce").fillna(0).astype(int)
        hist_df = hist_df.sort_values(["store", "item", "date"]).reset_index(drop=True)

        return model, feature_cols, inventory_config, metadata, hist_df
    except Exception as e:
        st.error(f"Error loading artifacts or dataset: {e}")
        st.stop()


@st.cache_data(show_spinner=False)
def run_recursive_forecast(
    _model,
    hist_series_df: pd.DataFrame,
    feature_cols: list,
    horizon_days: int,
) -> pd.DataFrame:
    """Predict day-by-day using a trailing lookback window so lag/rolling features stay fast."""
    working = hist_series_df[["date", "store", "item", "sales"]].sort_values("date").tail(MAX_LOOKBACK).copy()
    last_date = working["date"].max()
    store_val = int(working["store"].iloc[-1])
    item_val = int(working["item"].iloc[-1])

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )

    future_rows = pd.DataFrame({
        "date": future_dates,
        "store": store_val,
        "item": item_val,
        "sales": np.nan,
    })
    full_df = pd.concat([working, future_rows], ignore_index=True)

    preds = []
    for idx, f_date in enumerate(future_dates):
        window_slice = full_df.iloc[max(0, len(working) + idx - MAX_LOOKBACK): len(working) + idx + 1]
        feat_df = add_features_for_series(window_slice)
        X_step = feat_df.loc[feat_df["date"] == f_date, feature_cols].copy()

        for col in ["store", "item"]:
            if col in X_step.columns:
                X_step[col] = pd.to_numeric(X_step[col], errors="coerce").fillna(0).astype(int)
        for col in X_step.columns:
            if X_step[col].dtype == "object" or str(X_step[col].dtype).startswith("string"):
                X_step[col] = pd.to_numeric(X_step[col], errors="coerce").fillna(0.0)
            else:
                X_step[col] = X_step[col].fillna(0.0)

        y_hat = float(max(0.0, _model.predict(X_step)[0]))
        full_df.loc[full_df["date"] == f_date, "sales"] = y_hat
        preds.append({
            "date": f_date,
            "store": store_val,
            "item": item_val,
            "forecasted_sales": y_hat,
        })

    return pd.DataFrame(preds)


model, feature_cols, inventory_config, metadata, hist_df = load_artifacts()

all_stores = sorted(hist_df["store"].unique())
all_items = sorted(hist_df["item"].unique())

# --- Sidebar Controls ---
st.sidebar.header("User Selections")
selected_store = st.sidebar.selectbox("Select Store ID", all_stores)
selected_item = st.sidebar.selectbox("Select Item ID", all_items)
forecast_horizon_days = st.sidebar.slider("Forecast Horizon (days)", min_value=7, max_value=180, value=90)

st.sidebar.subheader("Inventory Parameters")
lead_time_days = st.sidebar.number_input(
    "Lead Time (days)",
    min_value=1,
    max_value=30,
    value=int(inventory_config.get("lead_time_days", 7)),
)
service_level = st.sidebar.slider(
    "Service Level",
    min_value=0.80,
    max_value=0.99,
    value=float(inventory_config.get("service_level", 0.95)),
    step=0.01,
)
holding_cost_per_unit = st.sidebar.number_input(
    "Holding Cost per Unit (daily)",
    min_value=0.01,
    value=float(inventory_config.get("holding_cost_per_unit", 0.10)),
    step=0.01,
)
ordering_cost = st.sidebar.number_input(
    "Ordering Cost (per order)",
    min_value=1.0,
    value=float(inventory_config.get("ordering_cost", 50.0)),
    step=1.0,
)

# --- Main Content ---
st.title("Demand Forecasting & Inventory Optimization")
st.caption("Recursive time-series demand forecasting paired with reorder point, safety stock, and EOQ inventory optimization.")

series_df = hist_df[
    (hist_df["store"] == selected_store) & (hist_df["item"] == selected_item)
].sort_values("date").copy()

if series_df.empty:
    st.warning(f"No historical sales found for Store {selected_store}, Item {selected_item}.")
    st.stop()

forecast_df = run_recursive_forecast(model, series_df, feature_cols, forecast_horizon_days)

start_str = forecast_df["date"].min().strftime("%Y-%m-%d")
end_str = forecast_df["date"].max().strftime("%Y-%m-%d")

st.subheader(f"Demand Forecast: Store {selected_store} | Item {selected_item}")
st.write(f"Forecast window: **{start_str}** to **{end_str}** ({forecast_horizon_days} days).")

recent_hist = series_df.tail(60)[["date", "sales"]].rename(columns={"sales": "units"})
recent_hist["type"] = "Historical Sales"

fut_plot = forecast_df[["date", "forecasted_sales"]].rename(columns={"forecasted_sales": "units"})
fut_plot["type"] = "Forecasted Demand"

combined_plot_df = pd.concat([recent_hist, fut_plot], ignore_index=True)
max_units = max(1.0, float(combined_plot_df["units"].max()) * 1.15)

fig_forecast = px.line(
    combined_plot_df,
    x="date",
    y="units",
    color="type",
    title=f"Recent History (60d) & {forecast_horizon_days}-Day Demand Forecast",
    labels={"units": "Units / Day", "date": "Date", "type": "Series"},
)
fig_forecast.update_layout(
    hovermode="x unified",
    height=380,
    yaxis=dict(range=[0, max_units]),
)
st.plotly_chart(fig_forecast, use_container_width=True)

# --- Inventory Optimization ---
st.subheader("Inventory Recommendations")

avg_daily_forecast = float(forecast_df["forecasted_sales"].mean())
total_horizon_demand = float(forecast_df["forecasted_sales"].sum())
daily_std = float(series_df["sales"].tail(90).std())
if np.isnan(daily_std):
    daily_std = 0.0

ddlt = avg_daily_forecast * lead_time_days
z_score = float(norm.ppf(service_level))
safety_stock = max(0.0, round(z_score * daily_std * np.sqrt(lead_time_days)))
reorder_point = max(0.0, round(ddlt + safety_stock))

annual_demand = avg_daily_forecast * 365.0
annual_holding_cost = holding_cost_per_unit * 365.0
eoq = max(0.0, round(np.sqrt((2.0 * annual_demand * ordering_cost) / annual_holding_cost))) if annual_holding_cost > 0 else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Daily Forecast", f"{avg_daily_forecast:.2f} units")
m2.metric("Demand During Lead Time", f"{ddlt:.1f} units")
m3.metric("Safety Stock", f"{safety_stock:.0f} units")
m4.metric("Reorder Point", f"{reorder_point:.0f} units")

m5, m6, m7, m8 = st.columns(4)
m5.metric("Economic Order Quantity (EOQ)", f"{eoq:.0f} units")
m6.metric("Horizon Total Demand", f"{total_horizon_demand:.0f} units")
m7.metric("Target Service Level", f"{service_level * 100:.0f}%")
m8.metric("Stockout Risk", f"{(1.0 - service_level) * 100:.2f}%")

policy_df = pd.DataFrame({
    "Inventory Metric": ["DDLT", "Safety Stock", "Reorder Point", "EOQ"],
    "Units": [round(ddlt, 1), safety_stock, reorder_point, eoq],
})
fig_inv = px.bar(
    policy_df,
    x="Inventory Metric",
    y="Units",
    color="Inventory Metric",
    text_auto=True,
    title="Replenishment Thresholds & Order Size (Units)",
)
fig_inv.update_layout(showlegend=False, height=320)
st.plotly_chart(fig_inv, use_container_width=True)

with st.expander("View Daily Forecast Table & CSV Export"):
    st.dataframe(forecast_df, use_container_width=True)
    st.download_button(
        label="Download Forecast CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_store_{selected_store}_item_{selected_item}.csv",
        mime="text/csv",
    )

# --- Compact Sidebar Metadata ---
st.sidebar.markdown("---")
st.sidebar.subheader("Model & Project Metadata")
if isinstance(metadata, dict):
    if "model_name" in metadata:
        st.sidebar.caption(f"**Model:** {metadata['model_name']}")
    if "target_variable" in metadata:
        st.sidebar.caption(f"**Target:** `{metadata['target_variable']}`")
    if "forecast_horizon" in metadata:
        st.sidebar.caption(f"**Horizon:** {metadata['forecast_horizon']}")
    with st.sidebar.expander("Full Metadata Details"):
        st.json(metadata)
