# Demand Forecasting and Inventory Optimization Application

An interactive Streamlit application that uses a trained XGBoost regressor to generate recursive multi-day sales forecasts per store and item, then calculates Demand During Lead Time (DDLT), Safety Stock, Reorder Point, and Economic Order Quantity (EOQ)[cite: 15, 16].

## Dashboard Preview

![Demand Forecasting and Inventory Optimization Dashboard](Demand%20Forecasting.jpg)

## Overview

Retail and supply chain teams need store- and item-level demand estimates alongside replenishment thresholds to balance stock availability against holding and ordering costs[cite: 16]. This dashboard combines historical sales context, recursive time-series forecasting with calendar, lag, and rolling features, interactive Plotly charts, and CSV export[cite: 16].

## Key Features

* Interactive selection of Store ID, Item ID, and forecast horizon[cite: 16].
* Configurable inventory parameters for lead time, service level, daily holding cost per unit, and per-order ordering cost[cite: 16].
* Recursive multi-day forecasting using calendar features, lag features (`1, 7, 14, 28, 30, 365`), and shifted rolling window statistics (`7, 14, 28, 30`).
* Inventory metrics covering Demand During Lead Time, Safety Stock, Reorder Point, Economic Order Quantity (EOQ), horizon total demand, and stockout risk[cite: 16].
* Interactive Plotly line and bar charts plus a daily forecast table with CSV download[cite: 16].
