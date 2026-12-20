from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

FORECASTING_DIR = OUTPUT_DIR / "forecasting"
EXPLAINABILITY_DIR = OUTPUT_DIR / "explainability"
ANOMALY_DIR = OUTPUT_DIR / "anomaly_detection"

SEGMENTATION_DIR = OUTPUT_DIR / "store_segmentation"
BEHAVIORAL_SEGMENTATION_DIR = (
    OUTPUT_DIR / "behavioral_store_segmentation"
)
SENSITIVITY_DIR = (
    OUTPUT_DIR / "behavioral_segmentation_sensitivity"
)

RECOMMENDATIONS_DIR = (
    OUTPUT_DIR / "business_recommendations"
)


# ============================================================
# GENERIC LOADERS
# ============================================================

@st.cache_data
def load_parquet(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_parquet(path)


@st.cache_data
def load_csv(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


@st.cache_data
def load_json(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# PROCESSED DATA
# ============================================================

def get_integrated_data():
    return load_parquet(
        PROCESSED_DIR / "integrated_retail_data.parquet"
    )


def get_feature_engineered_data():
    return load_parquet(
        PROCESSED_DIR / "feature_engineered_data.parquet"
    )


def get_forecast_ready_data():
    return load_parquet(
        PROCESSED_DIR / "forecast_ready_dataset.parquet"
    )


# ============================================================
# FORECASTING
# ============================================================

def get_forecasting_report():
    return load_json(
        FORECASTING_DIR / "final_model_evaluation_report.json"
    )


def get_test_predictions():
    return load_parquet(
        FORECASTING_DIR
        / "predictions"
        / "xgboost_tuned_test_predictions.parquet"
    )


# ============================================================
# ANOMALY DETECTION
# ============================================================

def get_anomaly_data():
    return load_parquet(
        ANOMALY_DIR / "retail_anomaly_results.parquet"
    )


# ============================================================
# STORE SEGMENTATION
# ============================================================

def get_structural_segmentation_report():
    return load_json(
        SEGMENTATION_DIR
        / "reports"
        / "store_segmentation_report.json"
    )


def get_behavioral_segmentation_report():
    return load_json(
        BEHAVIORAL_SEGMENTATION_DIR
        / "reports"
        / "behavioral_store_segmentation_report.json"
    )


def get_sensitivity_report():
    return load_json(
        SENSITIVITY_DIR
        / "reports"
        / "behavioral_sensitivity_report.json"
    )


# ============================================================
# BUSINESS RECOMMENDATIONS
# ============================================================

def get_business_recommendations():
    return load_json(
        RECOMMENDATIONS_DIR
        / "reports"
        / "integrated_business_recommendations.json"
    )


def get_business_recommendations_table():
    return load_csv(
        RECOMMENDATIONS_DIR
        / "tables"
        / "business_recommendations.csv"
    )


# ============================================================
# DATA VALIDATION
# ============================================================

def check_project_data():

    required_files = {
        "Integrated Dataset":
            PROCESSED_DIR / "integrated_retail_data.parquet",

        "Feature Engineered Dataset":
            PROCESSED_DIR / "feature_engineered_data.parquet",

        "Forecast Ready Dataset":
            PROCESSED_DIR / "forecast_ready_dataset.parquet",

        "Forecast Evaluation Report":
            FORECASTING_DIR / "final_model_evaluation_report.json",

        "Test Predictions":
            FORECASTING_DIR
            / "predictions"
            / "xgboost_tuned_test_predictions.parquet",

        "Anomaly Results":
            ANOMALY_DIR / "retail_anomaly_results.parquet",

        "Structural Segmentation":
            SEGMENTATION_DIR
            / "reports"
            / "store_segmentation_report.json",

        "Behavioral Segmentation":
            BEHAVIORAL_SEGMENTATION_DIR
            / "reports"
            / "behavioral_store_segmentation_report.json",

        "Sensitivity Analysis":
            SENSITIVITY_DIR
            / "reports"
            / "behavioral_sensitivity_report.json",

        "Business Recommendations":
            RECOMMENDATIONS_DIR
            / "reports"
            / "integrated_business_recommendations.json",
    }

    return {
        name: path.exists()
        for name, path in required_files.items()
    }