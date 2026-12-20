"""
INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION

PHASE 9: XGBOOST REGRESSION

Objective:
Develop an XGBoost regression model for one-week-ahead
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
import xgboost as xgb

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

RANDOM_FOREST_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "random_forest_validation_report.json"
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
    print("PHASE 9: XGBOOST REGRESSION")
    print("=" * 65)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nINFO: Loading forecasting dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Forecasting dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    print(f"INFO: Dataset shape: {df.shape}")

    required_columns = FEATURES + [
        TARGET,
        "Dataset_Split",
        "Date"
    ]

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

    train_df = df[
        df["Dataset_Split"] == "Train"
    ].copy()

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
    # Encode categorical features
    # --------------------------------------------------------

    print("\nINFO: Encoding categorical features...")

    category_mappings = {}

    for column in CATEGORICAL_FEATURES:

        categories = pd.Index(
            pd.concat(
                [
                    X_train[column],
                    X_validation[column]
                ],
                ignore_index=True
            ).dropna().unique()
        )

        mapping = {
            value: index
            for index, value in enumerate(categories)
        }

        category_mappings[column] = mapping

        X_train[column] = (
            X_train[column]
            .map(mapping)
            .fillna(-1)
            .astype(np.float32)
        )

        X_validation[column] = (
            X_validation[column]
            .map(mapping)
            .fillna(-1)
            .astype(np.float32)
        )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    X_train = X_train.astype(np.float32)

    X_validation = X_validation.astype(np.float32)

    y_train = y_train.astype(np.float32)

    y_validation = y_validation.astype(np.float32)

    # --------------------------------------------------------
    # Build XGBoost model
    # --------------------------------------------------------

    print("\nINFO: Building XGBRegressor...")

    model = xgb.XGBRegressor(

        objective="reg:squarederror",

        n_estimators=700,

        learning_rate=0.05,

        max_depth=8,

        min_child_weight=5,

        subsample=0.85,

        colsample_bytree=0.85,

        reg_alpha=0.1,

        reg_lambda=1.5,

        tree_method="hist",

        device="cpu",

        eval_metric="mae",

        n_jobs=-1,

        random_state=42

    )

    print("\nINFO: XGBoost configuration:")

    for parameter, value in model.get_params().items():

        if parameter in [
            "n_estimators",
            "learning_rate",
            "max_depth",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "tree_method",
            "device"
        ]:

            print(f"  {parameter:<20}: {value}")

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print("\nINFO: Training XGBoost model...")

    training_start = time.time()

    model.fit(
        X_train,
        y_train,
        verbose=False
    )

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
    # Load previous model reports
    # --------------------------------------------------------

    print("\nINFO: Loading previous model reports...")

    report_paths = {
        "Naive_Baseline": BASELINE_REPORT_PATH,
        "Gradient_Boosting": GRADIENT_REPORT_PATH,
        "Random_Forest": RANDOM_FOREST_REPORT_PATH
    }

    previous_metrics = {}

    for model_name, report_path in report_paths.items():

        if not report_path.exists():

            raise FileNotFoundError(
                f"Previous model report not found: {report_path}"
            )

        with open(
            report_path,
            "r",
            encoding="utf-8"
        ) as file:

            previous_report = json.load(file)

        if model_name == "Naive_Baseline":

            previous_metrics[model_name] = (
                previous_report[
                    "evaluation_metrics"
                ]["Validation"]
            )

        else:

            previous_metrics[model_name] = (
                previous_report["validation_metrics"]
            )

    comparison = {
        **previous_metrics,
        "XGBoost": metrics
    }

    # --------------------------------------------------------
    # Calculate improvements
    # --------------------------------------------------------

    baseline_metrics = previous_metrics["Naive_Baseline"]

    gradient_metrics = previous_metrics["Gradient_Boosting"]

    random_forest_metrics = previous_metrics["Random_Forest"]

    comparison_summary = {}

    for model_name, previous in previous_metrics.items():

        comparison_summary[
            f"XGBoost_vs_{model_name}_MAE_Improvement_Percent"
        ] = (
            (previous["MAE"] - metrics["MAE"])
            / previous["MAE"] * 100
        )

        comparison_summary[
            f"XGBoost_vs_{model_name}_WAPE_Improvement_Percent"
        ] = (
            (
                previous["WAPE_Percent"]
                - metrics["WAPE_Percent"]
            )
            / previous["WAPE_Percent"] * 100
        )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print("\nINFO: Saving trained model...")

    model_path = MODEL_DIR / "xgboost_model.joblib"

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "category_mappings": category_mappings
        },
        model_path,
        compress=3
    )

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
        / "xgboost_validation_predictions.parquet"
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
    # Save report
    # --------------------------------------------------------

    report = {

        "model_name": "XGBoost Regressor",

        "model_type": "Gradient Boosted Decision Trees",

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

        "category_mappings": category_mappings,

        "test_set_evaluated": False,

        "model_path": str(model_path),

        "validation_predictions_path": str(prediction_path)

    }

    report_path = (
        OUTPUT_DIR
        / "xgboost_validation_report.json"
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
    # Display validation results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("XGBOOST VALIDATION RESULTS")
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

    print("\nXGBOOST IMPROVEMENT")

    for metric, value in comparison_summary.items():

        print(f"{metric}: {value:.4f}%")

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
