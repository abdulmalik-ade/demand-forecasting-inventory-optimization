# Demand Forecasting and Inventory Optimization Application

This application provides interactive demand forecasts and inventory recommendations for various store-item combinations using a pre-trained XGBoost model.

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Setup and Installation](#setup-and-installation)
- [Running the Application](#running-the-application)
- [Project Structure](#project-structure)
- [Model Details](#model-details)

## Features

-   **Interactive Store/Item Selection**: Users can select specific stores and items to view their forecasts and recommendations.
-   **Demand Forecasting**: Generates future sales forecasts using a trained XGBoost model.
-   **Inventory Recommendations**: Provides optimal Reorder Points and Economic Order Quantities based on forecasts and configurable inventory parameters.
-   **Visualization**: Displays historical sales data for context.

## Prerequisites

Before you begin, ensure you have the following installed:

-   Python 3.8+
-   `pip` (Python package installer)

## Setup and Installation

1.  **Clone the repository (if applicable) or ensure all project files are in the same directory:**

    ```bash
    # If using Git
    git clone <repository-url>
    cd <project-directory>
    ```

2.  **Create a virtual environment (recommended):**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required Python packages:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Ensure model artifacts are present:**

    The application requires pre-trained model artifacts and configuration files. Make sure the `model_artifacts` directory is present in the root directory and contains the following files:
    -   `model.pkl`
    -   `feature_config.json`
    -   `inventory_config.json`
    -   `metadata.json`

    These files are generated during the model training and saving phases of the project.

5.  **Ensure raw data is present:**

    Place `train.csv` and `test.csv` in the root directory. These are the datasets used for training and for generating future forecast dates.
