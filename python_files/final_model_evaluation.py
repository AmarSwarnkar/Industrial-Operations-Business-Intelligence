from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "forecast_ready_dataset.parquet"
)

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_tuned_model.joblib"

BASELINE_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "baseline_forecasting_report.json"
)

PREDICTION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "predictions"
    / "xgboost_tuned_test_predictions.parquet"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "final_model_evaluation_report.json"
)


# ============================================================
# 2. METRIC CALCULATION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    errors = predicted - actual

    absolute_error_sum = np.sum(np.abs(errors))
    absolute_actual_sum = np.sum(np.abs(actual))

    wape = (
        absolute_error_sum / absolute_actual_sum * 100
        if absolute_actual_sum != 0
        else None
    )

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "WAPE_Percent": float(wape) if wape is not None else None,
        "Mean_Forecast_Bias": float(np.mean(errors)),
        "Observations": int(len(actual)),
    }


# ============================================================
# 3. LOAD MODEL AND DATA
# ============================================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("FINAL XGBOOST MODEL EVALUATION")
    print("=" * 70)

    print("\nLoading forecasting dataset...")

    data = pd.read_parquet(DATA_PATH)

    test_data = (
        data.loc[data["Dataset_Split"] == "Test"]
        .copy()
        .sort_values(["Date", "Store", "Dept"])
        .reset_index(drop=True)
    )

    if test_data.empty:
        raise ValueError("No test observations found.")

    print(f"Test observations: {len(test_data):,}")
    print(f"Unique test dates: {test_data['Date'].nunique()}")
    print(
        f"Test period: {test_data['Date'].min()} "
        f"to {test_data['Date'].max()}"
    )

    print("\nLoading tuned XGBoost model bundle...")

    model_bundle = joblib.load(MODEL_PATH)

    required_keys = [
        "model",
        "features",
        "categorical_features",
        "category_mappings",
        "best_configuration",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in model_bundle
    ]

    if missing_keys:
        raise KeyError(
            f"Model bundle is missing required keys: {missing_keys}"
        )

    model = model_bundle["model"]
    features = model_bundle["features"]
    categorical_features = model_bundle["categorical_features"]
    category_mappings = model_bundle["category_mappings"]

    print("Model loaded successfully.")

    # ========================================================
    # 4. PREPARE TEST FEATURES
    # ========================================================

    print("\nPreparing test features...")

    X_test = test_data[features].copy()

    for column in categorical_features:

        if column not in X_test.columns:
            raise KeyError(
                f"Categorical feature '{column}' is missing."
            )

        if column not in category_mappings:
            raise KeyError(
                f"Category mapping for '{column}' is missing."
            )

        X_test[column] = (
            X_test[column]
            .map(category_mappings[column])
            .fillna(-1)
            .astype(np.float32)
        )

    X_test = X_test.astype(np.float32)

    y_test = test_data["Weekly_Sales"].astype(np.float64)

    if X_test.isin([np.inf, -np.inf]).any().any():
        raise ValueError("Infinite values found in test features.")

    # ========================================================
    # 5. GENERATE FINAL PREDICTIONS
    # ========================================================

    print("\nGenerating test predictions...")

    predictions = model.predict(X_test)

    if not np.isfinite(predictions).all():
        raise ValueError("Model generated non-finite predictions.")

    tuned_metrics = calculate_metrics(y_test, predictions)

    print("\nTuned XGBoost Test Metrics")
    print("-" * 50)

    for metric, value in tuned_metrics.items():

        if isinstance(value, float):
            print(f"{metric}: {value:,.4f}")
        else:
            print(f"{metric}: {value:,}")

    # ========================================================
    # 6. LOAD BASELINE TEST METRICS
    # ========================================================

    print("\nLoading previously calculated baseline metrics...")

    with open(BASELINE_REPORT_PATH, "r", encoding="utf-8") as file:
        baseline_report = json.load(file)

    baseline_metrics = (
        baseline_report["evaluation_metrics"]["Test"]
    )

    baseline_mae = float(baseline_metrics["MAE"])
    baseline_wape = float(baseline_metrics["WAPE_Percent"])

    mae_improvement = (
        (baseline_mae - tuned_metrics["MAE"])
        / baseline_mae
        * 100
    )

    wape_improvement = (
        (baseline_wape - tuned_metrics["WAPE_Percent"])
        / baseline_wape
        * 100
    )

    comparison = {
        "MAE_Improvement_Percent": float(mae_improvement),
        "WAPE_Improvement_Percent": float(wape_improvement),
        "Baseline_MAE": baseline_mae,
        "Tuned_XGBoost_MAE": tuned_metrics["MAE"],
        "Baseline_WAPE_Percent": baseline_wape,
        "Tuned_XGBoost_WAPE_Percent": tuned_metrics["WAPE_Percent"],
    }

    print("\nBaseline vs Tuned XGBoost")
    print("-" * 50)
    print(f"Baseline MAE: {baseline_mae:,.4f}")
    print(f"Tuned XGBoost MAE: {tuned_metrics['MAE']:,.4f}")
    print(f"MAE improvement: {mae_improvement:.2f}%")
    print()
    print(f"Baseline WAPE: {baseline_wape:.4f}%")
    print(
        f"Tuned XGBoost WAPE: "
        f"{tuned_metrics['WAPE_Percent']:.4f}%"
    )
    print(f"WAPE improvement: {wape_improvement:.2f}%")

    # ========================================================
    # 7. SAVE TEST PREDICTIONS
    # ========================================================

    print("\nSaving test predictions...")

    prediction_data = pd.DataFrame({
        "Date": test_data["Date"].values,
        "Store": test_data["Store"].values,
        "Dept": test_data["Dept"].values,
        "Actual_Weekly_Sales": y_test.values,
        "Predicted_Weekly_Sales": predictions,
    })

    prediction_data["Forecast_Error"] = (
        prediction_data["Predicted_Weekly_Sales"]
        - prediction_data["Actual_Weekly_Sales"]
    )

    prediction_data["Absolute_Error"] = (
        prediction_data["Forecast_Error"].abs()
    )

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_data.to_parquet(
        PREDICTION_PATH,
        index=False
    )

    # ========================================================
    # 8. CREATE FINAL EVALUATION REPORT
    # ========================================================

    print("\nCreating final evaluation report...")

    report = {
        "project": "Integrated Retail Analytics for Store Optimization",
        "evaluation_type": "Final Tuned XGBoost Test Evaluation",

        "model": {
            "algorithm": "XGBoost Regressor",
            "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
            "selected_configuration": model_bundle["best_configuration"],
            "features": features,
            "categorical_features": categorical_features,
        },

        "test_dataset": {
            "observations": int(len(test_data)),
            "unique_dates": int(test_data["Date"].nunique()),
            "start_date": str(test_data["Date"].min().date()),
            "end_date": str(test_data["Date"].max().date()),
        },

        "forecasting_protocol": (
            "One-week-ahead rolling forecasting. Actual sales from "
            "the preceding week are assumed to be available when "
            "generating the next week's forecast. This is not a "
            "fixed-origin multi-week forecast."
        ),

        "evaluation_metrics": tuned_metrics,

        "baseline_test_metrics": baseline_metrics,

        "baseline_comparison": comparison,

        "test_set_methodology_note": (
            "The naive baseline was evaluated on the test partition "
            "during an earlier development phase. The test partition "
            "was not used to tune or select the XGBoost configurations. "
            "This prior baseline evaluation is disclosed for "
            "methodological transparency."
        ),

        "test_set_evaluated": True,

        "prediction_output": str(
            PREDICTION_PATH.relative_to(PROJECT_ROOT)
        ),

        "execution_time_seconds": round(
            time.time() - start_time,
            2
        ),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    # ========================================================
    # 9. FINAL STATUS
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL MODEL EVALUATION COMPLETED")
    print("=" * 70)

    print(f"\nPrediction file:\n{PREDICTION_PATH}")
    print(f"\nEvaluation report:\n{REPORT_PATH}")

    print(
        f"\nExecution time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()