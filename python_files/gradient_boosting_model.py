# ============================================================
# PROJECT: INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION
# PHASE 7: HISTOGRAM GRADIENT BOOSTING REGRESSION
# ============================================================

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "forecast_ready_dataset.parquet"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "forecasting"

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "hist_gradient_boosting.joblib"

REPORT_FILE = (
    OUTPUT_DIR / "gradient_boosting_validation_report.json"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

TARGET = "Weekly_Sales"

FEATURES = [
    "Store",
    "Dept",
    "Type",
    "Size",
    "Year",
    "Month",
    "Quarter",
    "WeekOfYear",
    "DayOfWeek",
    "IsHoliday",
    "Lag_1",
    "Lag_2",
    "Lag_4",
    "Lag_13",
    "Rolling_Mean_4",
    "Rolling_Mean_13",
    "Rolling_Std_4"
]

CATEGORICAL_FEATURES = [
    "Store",
    "Dept",
    "Type"
]


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    logger.info("Loading forecasting dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    # Preserve a consistent category vocabulary across partitions.
    # This uses feature labels only, not target information.

    for col in CATEGORICAL_FEATURES:

        df[col] = df[col].astype("category")

    logger.info("Dataset shape: %s", df.shape)

    return df


# ============================================================
# 4. PREPARE TRAINING AND VALIDATION DATA
# ============================================================

def prepare_data(df):

    logger.info("Preparing training and validation partitions...")

    train_df = df[
        df["Dataset_Split"] == "Train"
    ].copy()

    validation_df = df[
        df["Dataset_Split"] == "Validation"
    ].copy()

    X_train = train_df[FEATURES]

    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURES]

    y_validation = validation_df[TARGET]

    logger.info(
        "Training observations: %s",
        len(X_train)
    )

    logger.info(
        "Validation observations: %s",
        len(X_validation)
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# 5. BUILD MODEL
# ============================================================

def build_model():

    logger.info("Building HistGradientBoostingRegressor...")

    model = HistGradientBoostingRegressor(

        learning_rate=0.08,

        max_iter=200,

        max_leaf_nodes=31,

        min_samples_leaf=30,

        l2_regularization=1.0,

        categorical_features="from_dtype",

        early_stopping=False,

        random_state=42

    )

    return model


# ============================================================
# 6. EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    denominator = np.sum(
        np.abs(actual)
    )

    wape = (
        np.sum(
            np.abs(actual - predicted)
        ) / denominator * 100
        if denominator != 0
        else None
    )

    bias = np.mean(
        predicted - actual
    )

    return {

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2": float(r2),

        "WAPE_Percent": (
            float(wape)
            if wape is not None
            else None
        ),

        "Mean_Forecast_Bias": float(bias),

        "Observations": int(len(actual))
    }


# ============================================================
# 7. TRAIN MODEL
# ============================================================

def train_model(model, X_train, y_train):

    logger.info("Training gradient boosting model...")

    model.fit(
        X_train,
        y_train
    )

    logger.info("Model training completed.")

    return model


# ============================================================
# 8. VALIDATION
# ============================================================

def evaluate_model(
    model,
    X_validation,
    y_validation
):

    logger.info("Evaluating on validation data...")

    predictions = model.predict(
        X_validation
    )

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    return metrics, predictions


# ============================================================
# 9. BASELINE COMPARISON
# ============================================================

def compare_with_baseline(
    metrics,
    validation_predictions
):

    baseline_file = (
        OUTPUT_DIR /
        "baseline_forecasting_report.json"
    )

    with open(
        baseline_file,
        "r",
        encoding="utf-8"
    ) as file:

        baseline_report = json.load(file)

    baseline_metrics = (
        baseline_report["evaluation_metrics"]["Validation"]
    )

    comparison = {

        "Baseline_WAPE": baseline_metrics["WAPE_Percent"],

        "Gradient_Boosting_WAPE": (
            metrics["WAPE_Percent"]
        ),

        "Baseline_MAE": baseline_metrics["MAE"],

        "Gradient_Boosting_MAE": metrics["MAE"],

        "WAPE_Improvement_Percent": (

            (
                baseline_metrics["WAPE_Percent"]
                - metrics["WAPE_Percent"]
            )
            / baseline_metrics["WAPE_Percent"]
            * 100
        ),

        "MAE_Improvement_Percent": (

            (
                baseline_metrics["MAE"]
                - metrics["MAE"]
            )
            / baseline_metrics["MAE"]
            * 100
        )
    }

    return comparison


# ============================================================
# 10. SAVE MODEL
# ============================================================

def save_model(model):

    logger.info("Saving trained model...")

    joblib.dump(
        model,
        MODEL_FILE
    )

    logger.info(
        "Model saved: %s",
        MODEL_FILE
    )


# ============================================================
# 11. SAVE REPORT
# ============================================================

def save_report(metrics, comparison):

    report = {

        "model": "HistGradientBoostingRegressor",

        "forecasting_strategy": (
            "One-week-ahead rolling forecast"
        ),

        "target": TARGET,

        "features": FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "hyperparameters": {

            "learning_rate": 0.08,

            "max_iter": 200,

            "max_leaf_nodes": 31,

            "min_samples_leaf": 30,

            "l2_regularization": 1.0,

            "early_stopping": False,

            "random_state": 42
        },

        "validation_metrics": metrics,

        "baseline_comparison": comparison
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    logger.info(
        "Report saved: %s",
        REPORT_FILE
    )


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("INTEGRATED RETAIL ANALYTICS")

    print("PHASE 7: GRADIENT BOOSTING MODEL")

    print("=" * 65)

    df = load_data()

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = prepare_data(df)

    model = build_model()

    model = train_model(
        model,
        X_train,
        y_train
    )

    metrics, predictions = evaluate_model(
        model,
        X_validation,
        y_validation
    )

    comparison = compare_with_baseline(
        metrics,
        predictions
    )

    save_model(model)

    save_report(
        metrics,
        comparison
    )

    print("\n" + "=" * 65)

    print("GRADIENT BOOSTING VALIDATION RESULTS")

    print("=" * 65)

    for metric, value in metrics.items():

        if isinstance(value, float):

            print(
                f"{metric}: {value:,.4f}"
            )

        else:

            print(
                f"{metric}: {value}"
            )

    print("\nBASELINE COMPARISON")

    print("-" * 40)

    for metric, value in comparison.items():

        print(
            f"{metric}: {value:,.4f}"
        )

    print("\n" + "=" * 65)

    print("MODEL DEVELOPMENT COMPLETED")

    print("=" * 65)

    print("\nSaved model:")

    print(MODEL_FILE)

    print("\nSaved report:")

    print(REPORT_FILE)

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()