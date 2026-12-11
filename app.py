
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
from scipy.stats import norm
import datetime

# --- Page Configuration ---
st.set_page_config(layout="wide", page_title="Deployment: Demand Forecasting & Inventory Optimization")

# --- Constants ---
ARTIFACTS_DIR = 'model_artifacts'

# --- Feature Engineering Functions (replicated from training notebook) ---
def create_calendar_features(df):
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int) # Saturday=5, Sunday=6
    return df

def create_lag_features(df):
    # Ensure data is sorted for correct lag calculation
    df = df.sort_values(by=['store', 'item', 'date'])
    lags = [1, 7, 14, 28, 30, 365] # Define the lags to create
    for lag in lags:
        df[f'sales_lag_{lag}'] = df.groupby(['store', 'item'])['sales'].transform(lambda x: x.shift(lag))
    return df

def create_rolling_features(df):
    # Ensure data is sorted for correct rolling calculation
    df = df.sort_values(by=['store', 'item', 'date'])
    windows = [7, 14, 28, 30] # Define rolling windows
    for window in windows:
        # Rolling mean, shifted by 1 to prevent data leakage
        df[f'rolling_mean_{window}'] = df.groupby(['store', 'item'])['sales'].transform(lambda x: x.shift(1).rolling(window=window).mean())
        # Rolling standard deviation, shifted by 1 to prevent data leakage
        df[f'rolling_std_{window}'] = df.groupby(['store', 'item'])['sales'].transform(lambda x: x.shift(1).rolling(window=window).std())
    return df

# --- Data & Model Loading ---
@st.cache_resource
def load_artifacts():
    try:
        # Load model
        model_path = f'{ARTIFACTS_DIR}/model.pkl'
        model = joblib.load(model_path)

        # Load feature configuration
        feature_config_path = f'{ARTIFACTS_DIR}/feature_config.json'
        with open(feature_config_path, 'r') as f:
            feature_config = json.load(f)
        feature_cols = feature_config['feature_columns']

        # Load inventory configuration
        inventory_config_path = f'{ARTIFACTS_DIR}/inventory_config.json'
        with open(inventory_config_path, 'r') as f:
            inventory_config = json.load(f)

        # Load metadata
        metadata_path = f'{ARTIFACTS_DIR}/metadata.json'
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # Load original training data for historical context and feature engineering
        train_df = pd.read_csv('train.csv')
        train_df['date'] = pd.to_datetime(train_df['date'])
        train_df = train_df.sort_values(by=['date', 'store', 'item']).reset_index(drop=True)

        # Load original test data for potential forecast dates, but primarily to get unique store/item combinations
        test_df = pd.read_csv('test.csv')
        test_df['date'] = pd.to_datetime(test_df['date'])
        test_df = test_df.sort_values(by=['date', 'store', 'item']).reset_index(drop=True)

        return model, feature_cols, inventory_config, metadata, train_df, test_df

    except Exception as e:
        st.error(f"Error loading artifacts: {e}. Make sure 'model_artifacts' directory and 'train.csv'/'test.csv' exist and contain all necessary files.")
        st.stop()

model, feature_cols, inventory_config, metadata, historical_train_df, historical_test_df = load_artifacts()

# Extract unique stores and items from historical data
all_stores = sorted(historical_train_df['store'].unique())
all_items = sorted(historical_train_df['item'].unique())

# --- Streamlit UI ---
st.title("🚀 Demand Forecasting & Inventory Optimization - Deployment")
st.markdown("This application leverages a trained machine learning model to provide future demand forecasts and actionable inventory recommendations.")

# --- Sidebar for User Selections ---
st.sidebar.header("⚙️ User Selections")

selected_store = st.sidebar.selectbox("Select Store ID", all_stores)
selected_item = st.sidebar.selectbox("Select Item ID", all_items)

forecast_horizon_days = st.sidebar.slider("Forecast Horizon (days)", min_value=1, max_value=180, value=90)

# Inventory Parameters (editable, with defaults from config)
st.sidebar.subheader("Inventory Parameters")
lead_time_days = st.sidebar.number_input(
    "Lead Time (days)",
    min_value=1,
    max_value=30,
    value=inventory_config.get('lead_time_days', 7)
)
service_level = st.sidebar.slider(
    "Service Level",
    min_value=0.80,
    max_value=0.99,
    value=inventory_config.get('service_level', 0.95),
    step=0.01
)
holding_cost_per_unit = st.sidebar.number_input(
    "Holding Cost per Unit (daily)",
    min_value=0.01,
    value=inventory_config.get('holding_cost_per_unit', 0.10),
    step=0.01
)
ordering_cost = st.sidebar.number_input(
    "Ordering Cost (per order)",
    min_value=1.0,
    value=inventory_config.get('ordering_cost', 50.0),
    step=1.0
)

# --- Main Content ---
st.header(f"Forecast & Recommendations for Store {selected_store}, Item {selected_item}")

# Filter historical data for selected store and item
hist_data_filtered = historical_train_df[
    (historical_train_df['store'] == selected_store) &
    (historical_train_df['item'] == selected_item)
].copy()

if hist_data_filtered.empty:
    st.warning(f"No historical data found for Store {selected_store}, Item {selected_item}.")
else:
    # Determine the start date for forecasting (day after last historical date)
    last_hist_date = hist_data_filtered['date'].max()
    forecast_start_date = last_hist_date + pd.Timedelta(days=1)
    forecast_end_date = forecast_start_date + pd.Timedelta(days=forecast_horizon_days - 1)

    st.subheader("📈 Demand Forecast")
    st.write(f"Forecasting demand from **{forecast_start_date.strftime('%Y-%m-%d')}** to **{forecast_end_date.strftime('%Y-%m-%d')}**.")

    # Create a DataFrame for future dates for the selected store/item
    future_dates = pd.date_range(start=forecast_start_date, end=forecast_end_date)
    future_df_single_item = pd.DataFrame({
        'date': future_dates,
        'store': selected_store,
        'item': selected_item,
        'sales': np.nan # Placeholder for sales
    })

    # Combine historical and future data for feature engineering
    # Need to select relevant columns from hist_data_filtered that create_calendar/lag/rolling expect
    # Specifically, we need 'date', 'store', 'item', 'sales'
    combined_df_for_fe = pd.concat([
        hist_data_filtered[['date', 'store', 'item', 'sales']],
        future_df_single_item[['date', 'store', 'item', 'sales']]
    ], ignore_index=True)

    # Apply feature engineering
    combined_df_for_fe = create_calendar_features(combined_df_for_fe)
    combined_df_for_fe = create_lag_features(combined_df_for_fe)
    combined_df_for_fe = create_rolling_features(combined_df_for_fe)

    # Extract features for the future period (where 'sales' is NaN originally)
    X_predict = combined_df_for_fe[combined_df_for_fe['date'].isin(future_dates)].copy()

    # Drop rows with NaN in feature columns (occurs at very beginning of series due to lags/rolling)
    initial_rows = X_predict.shape[0]
    X_predict.dropna(subset=feature_cols, inplace=True)
    if X_predict.shape[0] < initial_rows:
        st.warning(f"Removed {initial_rows - X_predict.shape[0]} rows from the start of the forecast period due to insufficient historical data for feature calculation (e.g., for 365-day lag).")


    if not X_predict.empty:
        # Make predictions
        forecasted_sales_raw = model.predict(X_predict[feature_cols])
        forecasted_sales = np.maximum(0, forecasted_sales_raw) # Clip negative predictions

        # Add predictions to a DataFrame
        forecast_results_df = X_predict.copy()
        forecast_results_df['forecasted_sales'] = forecasted_sales

        # Display forecast chart
        fig = px.line(
            forecast_results_df,
            x='date',
            y='forecasted_sales',
            title=f'Forecasted Daily Sales for Store {selected_store}, Item {selected_item}',
            labels={'forecasted_sales': 'Forecasted Sales', 'date': 'Date'}
        )
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        # Calculate average daily forecast for inventory calculations
        avg_daily_forecast = forecast_results_df['forecasted_sales'].mean()
        st.metric(label="Average Daily Forecasted Sales", value=f"{avg_daily_forecast:.2f} units")

        # --- Inventory Recommendations ---
        st.subheader("📦 Inventory Recommendations")

        # Get historical daily demand standard deviation for the selected item
        daily_demand_std_dev = hist_data_filtered['sales'].std()
        if pd.isna(daily_demand_std_dev):
            daily_demand_std_dev = 0 # Handle case of constant historical sales

        # 1. Demand During Lead Time (DDLT)
        ddlt = avg_daily_forecast * lead_time_days

        # 2. Safety Stock
        z_score = norm.ppf(service_level)
        safety_stock = z_score * daily_demand_std_dev * np.sqrt(lead_time_days)
        safety_stock = np.maximum(0, np.round(safety_stock)) # Ensure non-negative and integer

        # 3. Reorder Point (RP)
        reorder_point = ddlt + safety_stock
        reorder_point = np.maximum(0, np.round(reorder_point)) # Ensure non-negative and integer

        # 4. Economic Order Quantity (EOQ)
        annual_demand = avg_daily_forecast * 365 # Annualize daily forecast
        annual_holding_cost = holding_cost_per_unit * 365 # Annualize daily holding cost

        if annual_holding_cost > 0: # Avoid division by zero
            eoq = np.sqrt((2 * annual_demand * ordering_cost) / annual_holding_cost)
            eoq = np.maximum(0, np.round(eoq)) # Ensure non-negative and integer
        else:
            eoq = 0 # Cannot calculate EOQ if holding cost is zero

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="Demand During Lead Time", value=f"{ddlt:.2f} units")
            st.metric(label="Safety Stock", value=f"{safety_stock:.0f} units")
        with col2:
            st.metric(label="Reorder Point", value=f"{reorder_point:.0f} units", help="Place a new order when inventory drops to this level.")
            st.metric(label="Economic Order Quantity (EOQ)", value=f"{eoq:.0f} units", help="Optimal order size to minimize total inventory costs.")
        with col3:
            st.metric(label="Service Level", value=f"{service_level*100:.0f}%")
            st.metric(label="Risk of Stockout", value=f"{(1-service_level)*100:.2f}%", help="Probability of running out of stock for the selected service level.")

        st.markdown("--- This helps in making informed replenishment decisions. ---")

    else:
        st.warning("Could not generate forecast due to insufficient data for feature calculation within the selected forecast horizon.")

# --- Display Model Metadata ---
st.sidebar.markdown("---")
st.sidebar.subheader("Model & Project Metadata")
st.sidebar.json(metadata)

st.sidebar.info(
    "This application is powered by Streamlit and uses a pre-trained XGBoost model."
)
