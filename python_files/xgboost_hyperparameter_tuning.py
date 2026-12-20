"""
INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION

PHASE 10: XGBOOST HYPERPARAMETER TUNING

Objective:
Evaluate selected XGBoost configurations and identify the
best-performing configuration using chronological validation.

Important:
- Training partition is used for fitting.
- Validation partition is used for model selection.
- Test partition remains completely untouched.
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
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecast_ready_dataset.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "forecasting"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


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
# 2. HYPERPARAMETER CONFIGURATIONS
# ============================================================

CONFIGURATIONS = [

    {
        "name": "Original_Benchmark",
        "n_estimators": 700,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5
    },

    {
        "name": "Shallower_Trees",
        "n_estimators": 900,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5
    },

    {
        "name": "Deeper_Trees",
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 10,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5
    },

    {
        "name": "Lower_Learning_Rate",
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5
    },

    {
        "name": "Higher_Regularization",
        "n_estimators": 800,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0
    },

    {
        "name": "Balanced_Configuration",
        "n_estimators": 800,
        "learning_rate": 0.04,
        "max_depth": 7,
        "min_child_weight": 7,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0
    }

]


# ============================================================
# 3. EVALUATION FUNCTION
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
        "WAPE_Percent": (
            float(wape) if wape is not None else None
        ),
        "Mean_Forecast_Bias": float(bias),
        "Observations": int(len(actual))
    }


# ============================================================
# 4. CATEGORY ENCODING
# ============================================================

def prepare_features(X_train, X_validation):

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    category_mappings = {}

    for column in CATEGORICAL_FEATURES:

        categories = pd.Index(
            X_train[column].dropna().unique()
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

    X_train = X_train.astype(np.float32)

    X_validation = X_validation.astype(np.float32)

    return X_train, X_validation, category_mappings


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    total_start = time.time()

    print("\n" + "=" * 70)
    print("INTEGRATED RETAIL ANALYTICS")
    print("PHASE 10: XGBOOST HYPERPARAMETER TUNING")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nINFO: Loading forecasting dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_parquet(DATA_PATH)

    print(f"INFO: Dataset shape: {df.shape}")

    required_columns = (
        FEATURES + [TARGET, "Dataset_Split", "Date"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Create partitions
    # --------------------------------------------------------

    print("\nINFO: Preparing chronological partitions...")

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

    y_train = train_df[TARGET].astype(np.float32)

    X_validation = validation_df[FEATURES].copy()

    y_validation = validation_df[TARGET].astype(np.float32)

    # --------------------------------------------------------
    # Prepare categorical features
    # --------------------------------------------------------

    print("\nINFO: Encoding categorical variables...")

    (
        X_train,
        X_validation,
        category_mappings
    ) = prepare_features(
        X_train,
        X_validation
    )

    # --------------------------------------------------------
    # Model tuning
    # --------------------------------------------------------

    results = []

    best_model = None

    best_configuration = None

    best_metrics = None

    best_predictions = None

    best_wape = float("inf")

    print("\nINFO: Starting hyperparameter experiments...")

    print(
        f"\nTotal configurations: {len(CONFIGURATIONS)}"
    )

    for index, configuration in enumerate(
        CONFIGURATIONS,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"EXPERIMENT {index}/{len(CONFIGURATIONS)}"
        )

        print(
            f"Configuration: {configuration['name']}"
        )

        print("-" * 70)

        parameters = {
            key: value
            for key, value in configuration.items()
            if key != "name"
        }

        model = xgb.XGBRegressor(

            objective="reg:squarederror",

            **parameters,

            tree_method="hist",

            device="cpu",

            eval_metric="mae",

            n_jobs=-1,

            random_state=42

        )

        experiment_start = time.time()

        model.fit(
            X_train,
            y_train,
            verbose=False
        )

        training_time = time.time() - experiment_start

        predictions = model.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        print(
            f"Training time: {training_time:.2f} seconds"
        )

        print(f"MAE: {metrics['MAE']:,.4f}")

        print(f"RMSE: {metrics['RMSE']:,.4f}")

        print(f"R2: {metrics['R2']:.4f}")

        print(
            f"WAPE: {metrics['WAPE_Percent']:.4f}%"
        )

        print(
            f"Forecast Bias: "
            f"{metrics['Mean_Forecast_Bias']:,.4f}"
        )

        experiment_result = {

            "configuration": configuration["name"],

            "parameters": parameters,

            "metrics": metrics,

            "training_time_seconds": float(training_time)

        }

        results.append(experiment_result)

        # Select the best configuration using validation WAPE.
        # MAE is used as the secondary metric.

        is_better = (
            metrics["WAPE_Percent"] < best_wape
            or (
                metrics["WAPE_Percent"] == best_wape
                and (
                    best_metrics is None
                    or metrics["MAE"] < best_metrics["MAE"]
                )
            )
        )

        if is_better:

            best_wape = metrics["WAPE_Percent"]

            best_model = model

            best_configuration = configuration.copy()

            best_metrics = metrics.copy()

            best_predictions = predictions.copy()

            print(
                "\nINFO: New best configuration identified."
            )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    print("\nINFO: Saving best tuned model...")

    model_path = (
        MODEL_DIR
        / "xgboost_tuned_model.joblib"
    )

    model_bundle = {

        "model": best_model,

        "features": FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "category_mappings": category_mappings,

        "best_configuration": best_configuration

    }

    joblib.dump(
        model_bundle,
        model_path,
        compress=3
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_output = pd.DataFrame({

        "Actual_Weekly_Sales": y_validation.to_numpy(),

        "Predicted_Weekly_Sales": best_predictions,

        "Forecast_Error": (
            best_predictions - y_validation.to_numpy()
        ),

        "Absolute_Error": np.abs(
            best_predictions - y_validation.to_numpy()
        ),

        "Date": validation_df["Date"].to_numpy(),

        "Store": validation_df["Store"].to_numpy(),

        "Dept": validation_df["Dept"].to_numpy()

    })

    prediction_path = (
        PREDICTION_DIR
        / "xgboost_tuned_validation_predictions.parquet"
    )

    prediction_output.to_parquet(
        prediction_path,
        index=False
    )

    # --------------------------------------------------------
    # Sort experiment results
    # --------------------------------------------------------

    results_sorted = sorted(
        results,
        key=lambda item: (
            item["metrics"]["WAPE_Percent"],
            item["metrics"]["MAE"]
        )
    )

    # --------------------------------------------------------
    # Create report
    # --------------------------------------------------------

    report = {

        "phase": "Phase 10 - XGBoost Hyperparameter Tuning",

        "selection_method": (
            "Lowest validation WAPE, with MAE as secondary metric"
        ),

        "forecasting_objective": (
            "One-week-ahead retail sales forecasting"
        ),

        "training_observations": int(len(train_df)),

        "validation_observations": int(len(validation_df)),

        "configurations_tested": len(CONFIGURATIONS),

        "best_configuration": best_configuration,

        "best_validation_metrics": best_metrics,

        "all_experiment_results": results_sorted,

        "test_set_evaluated": False,

        "model_path": str(model_path),

        "validation_predictions_path": str(prediction_path)

    }

    report_path = (
        OUTPUT_DIR
        / "xgboost_hyperparameter_tuning_report.json"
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

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("HYPERPARAMETER TUNING RESULTS")

    print("=" * 70)

    print(
        f"\n{'Configuration':<28}"
        f"{'MAE':>13}"
        f"{'RMSE':>13}"
        f"{'WAPE':>12}"
    )

    print("-" * 70)

    for result in results_sorted:

        metrics = result["metrics"]

        print(
            f"{result['configuration']:<28}"
            f"{metrics['MAE']:>13,.2f}"
            f"{metrics['RMSE']:>13,.2f}"
            f"{metrics['WAPE_Percent']:>11.4f}%"
        )

    print("\nBEST CONFIGURATION")

    print("-" * 70)

    print(best_configuration["name"])

    print("\nBest validation metrics:")

    for metric, value in best_metrics.items():

        if isinstance(value, float):

            print(f"{metric}: {value:,.4f}")

        else:

            print(f"{metric}: {value:,}")

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    total_time = time.time() - total_start

    print("\n" + "=" * 70)

    print("HYPERPARAMETER TUNING COMPLETED")

    print("=" * 70)

    print(
        f"\nTotal execution time: {total_time:.2f} seconds"
    )

    print(f"\nSaved model:\n{model_path}")

    print(f"\nSaved report:\n{report_path}")

    print(f"\nSaved predictions:\n{prediction_path}")

    print("\nTest partition remains untouched.")

    print("\n" + "=" * 70)


if __name__ == "__main__":

    main()