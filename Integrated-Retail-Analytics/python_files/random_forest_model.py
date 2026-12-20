"""
INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION

PHASE 8: RANDOM FOREST REGRESSION

Objective:
Develop a Random Forest regression model for one-week-ahead
retail sales forecasting.

Evaluation:
Training and validation partitions only.
The test partition remains untouched.
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecast_ready_dataset.parquet"
)

BASELINE_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "baseline_forecasting_report.json"
)

GRADIENT_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "gradient_boosting_validation_report.json"
)

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "forecasting"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

TARGET = "Weekly_Sales"

CATEGORICAL_FEATURES = [
    "Store",
    "Dept",
    "Type"
]


# ============================================================
# 2. EVALUATION FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    denominator = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(errors)) / denominator * 100
        if denominator != 0
        else None
    )

    bias = np.mean(predicted - actual)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "WAPE_Percent": float(wape) if wape is not None else None,
        "Mean_Forecast_Bias": float(bias),
        "Observations": int(len(actual))
    }


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    print("\n" + "=" * 65)
    print("INTEGRATED RETAIL ANALYTICS")
    print("PHASE 8: RANDOM FOREST REGRESSION")
    print("=" * 65)

    # --------------------------------------------------------
    # Load forecasting dataset
    # --------------------------------------------------------

    print("\nINFO: Loading forecasting dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Forecasting dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    print(f"INFO: Dataset shape: {df.shape}")

    required_columns = FEATURES + [TARGET, "Dataset_Split"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Prepare partitions
    # --------------------------------------------------------

    print("\nINFO: Preparing training and validation partitions...")

    train_df = df[df["Dataset_Split"] == "Train"].copy()

    validation_df = df[
        df["Dataset_Split"] == "Validation"
    ].copy()

    print(f"INFO: Training observations: {len(train_df)}")
    print(f"INFO: Validation observations: {len(validation_df)}")

    if train_df.empty or validation_df.empty:
        raise ValueError(
            "Training or validation partition is empty."
        )

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].copy()

    X_validation = validation_df[FEATURES].copy()
    y_validation = validation_df[TARGET].copy()

    # --------------------------------------------------------
    # Categorical feature preparation
    # --------------------------------------------------------

    print("\nINFO: Preparing categorical features...")

    for column in CATEGORICAL_FEATURES:

        categories = pd.Index(
            pd.concat(
                [X_train[column], X_validation[column]],
                ignore_index=True
            ).dropna().unique()
        )

        X_train[column] = pd.Categorical(
            X_train[column],
            categories=categories
        )

        X_validation[column] = pd.Categorical(
            X_validation[column],
            categories=categories
        )

    # Random Forest requires numerical input.
    # Convert categorical columns into integer category codes.

    for column in CATEGORICAL_FEATURES:

        X_train[column] = X_train[column].cat.codes.astype(
            np.int32
        )

        X_validation[column] = (
            X_validation[column].cat.codes.astype(np.int32)
        )

    # Convert all features to numeric types.

    X_train = X_train.astype(np.float32)
    X_validation = X_validation.astype(np.float32)

    y_train = y_train.astype(np.float32)
    y_validation = y_validation.astype(np.float32)

    # --------------------------------------------------------
    # Build Random Forest
    # --------------------------------------------------------

    print("\nINFO: Building RandomForestRegressor...")

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=0.8,
        bootstrap=True,
        n_jobs=-1,
        random_state=42
    )

    print("\nINFO: Random Forest configuration:")
    print("  n_estimators       : 100")
    print("  max_depth          : 20")
    print("  min_samples_split  : 10")
    print("  min_samples_leaf   : 5")
    print("  max_features       : 0.8")
    print("  n_jobs             : -1")

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print("\nINFO: Training Random Forest model...")

    training_start = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - training_start

    print("INFO: Model training completed.")

    print(
        f"INFO: Training time: {training_time:.2f} seconds"
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    print("\nINFO: Generating validation predictions...")

    predictions = model.predict(X_validation)

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    # --------------------------------------------------------
    # Compare with existing models
    # --------------------------------------------------------

    print("\nINFO: Loading previous model reports...")

    with open(
        BASELINE_REPORT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        baseline_report = json.load(file)

    with open(
        GRADIENT_REPORT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        gradient_report = json.load(file)

    baseline_metrics = (
        baseline_report["evaluation_metrics"]["Validation"]
    )

    gradient_metrics = (
        gradient_report["validation_metrics"]
    )

    comparison = {
        "Naive_Baseline": baseline_metrics,
        "Gradient_Boosting": gradient_metrics,
        "Random_Forest": metrics
    }

    baseline_wape = baseline_metrics["WAPE_Percent"]
    gradient_wape = gradient_metrics["WAPE_Percent"]
    random_forest_wape = metrics["WAPE_Percent"]

    baseline_mae = baseline_metrics["MAE"]
    gradient_mae = gradient_metrics["MAE"]
    random_forest_mae = metrics["MAE"]

    comparison_summary = {
        "Random_Forest_vs_Baseline_WAPE_Improvement_Percent": (
            (baseline_wape - random_forest_wape)
            / baseline_wape * 100
        ),
        "Random_Forest_vs_Gradient_Boosting_WAPE_Improvement_Percent": (
            (gradient_wape - random_forest_wape)
            / gradient_wape * 100
        ),
        "Random_Forest_vs_Baseline_MAE_Improvement_Percent": (
            (baseline_mae - random_forest_mae)
            / baseline_mae * 100
        ),
        "Random_Forest_vs_Gradient_Boosting_MAE_Improvement_Percent": (
            (gradient_mae - random_forest_mae)
            / gradient_mae * 100
        )
    }

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------

    print("\nINFO: Saving trained model...")

    model_path = MODEL_DIR / "random_forest_model.joblib"

    joblib.dump(model, model_path, compress=3)

    print(f"INFO: Model saved: {model_path}")

    # --------------------------------------------------------
    # Save validation predictions
    # --------------------------------------------------------

    prediction_output = pd.DataFrame({

        "Actual_Weekly_Sales": y_validation.to_numpy(),

        "Predicted_Weekly_Sales": predictions,

        "Forecast_Error": (
            predictions - y_validation.to_numpy()
        ),

        "Absolute_Error": np.abs(
            predictions - y_validation.to_numpy()
        ),

        "Date": validation_df["Date"].to_numpy(),

        "Store": validation_df["Store"].to_numpy(),

        "Dept": validation_df["Dept"].to_numpy()

    })

    prediction_path = (
        OUTPUT_DIR
        / "predictions"
        / "random_forest_validation_predictions.parquet"
    )

    prediction_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_output.to_parquet(
        prediction_path,
        index=False
    )

    # --------------------------------------------------------
    # Save validation report
    # --------------------------------------------------------

    report = {

        "model_name": "Random Forest Regressor",

        "model_type": "Ensemble Tree-Based Regression",

        "forecasting_objective": (
            "One-week-ahead retail sales forecasting"
        ),

        "target": TARGET,

        "features": FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "training_observations": int(len(train_df)),

        "validation_observations": int(len(validation_df)),

        "training_time_seconds": float(training_time),

        "validation_metrics": metrics,

        "model_comparison": comparison,

        "comparison_summary": comparison_summary,

        "model_parameters": model.get_params(),

        "test_set_evaluated": False,

        "model_path": str(model_path),

        "validation_predictions_path": str(prediction_path)

    }

    report_path = (
        OUTPUT_DIR
        / "random_forest_validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print(f"INFO: Report saved: {report_path}")

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RANDOM FOREST VALIDATION RESULTS")
    print("=" * 65)

    for metric, value in metrics.items():

        if isinstance(value, float):
            print(f"{metric}: {value:,.4f}")
        else:
            print(f"{metric}: {value:,}")

    print("\nMODEL COMPARISON")
    print("-" * 65)

    print(
        f"{'Model':<25}"
        f"{'MAE':>15}"
        f"{'WAPE':>15}"
    )

    print("-" * 65)

    for model_name, model_metrics in comparison.items():

        print(
            f"{model_name:<25}"
            f"{model_metrics['MAE']:>15,.2f}"
            f"{model_metrics['WAPE_Percent']:>14.4f}%"
        )

    print("\nRANDOM FOREST IMPROVEMENT")

    for metric, value in comparison_summary.items():

        print(
            f"{metric}: {value:.4f}%"
        )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    total_time = time.time() - start_time

    print("\n" + "=" * 65)
    print("MODEL DEVELOPMENT COMPLETED")
    print("=" * 65)

    print(f"\nTotal execution time: {total_time:.2f} seconds")

    print(f"\nSaved model:\n{model_path}")

    print(f"\nSaved report:\n{report_path}")

    print(f"\nSaved predictions:\n{prediction_path}")

    print("\nTest partition remains untouched.")

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()