# ============================================================
# PROJECT: INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION
# PHASE 6: BASELINE FORECASTING MODEL
# ============================================================

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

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

PREDICTION_DIR = OUTPUT_DIR / "predictions"

REPORT_FILE = (
    OUTPUT_DIR / "baseline_forecasting_report.json"
)

PREDICTION_FILE = (
    PREDICTION_DIR / "baseline_predictions.parquet"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    logger.info("Loading forecasting dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    logger.info("Dataset shape: %s", df.shape)

    return df


# ============================================================
# 3. BASELINE PREDICTION
# ============================================================

def generate_baseline_predictions(df):

    logger.info("Generating naive baseline predictions...")

    # Naive forecasting:
    # Next week's sales = previous week's actual sales.

    df = df.copy()

    df["Baseline_Prediction"] = df["Lag_1"]

    return df


# ============================================================
# 4. EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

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

    # Weighted Absolute Percentage Error.
    # Absolute denominator handles negative sales values.

    denominator = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(actual - predicted))
        / denominator * 100
        if denominator != 0
        else None
    )

    bias = np.mean(predicted - actual)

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
# 5. EVALUATE DATA PARTITIONS
# ============================================================

def evaluate_partitions(df):

    logger.info("Evaluating baseline forecasting model...")

    results = {}

    for split in [
        "Train",
        "Validation",
        "Test"
    ]:

        subset = df[
            df["Dataset_Split"] == split
        ].copy()

        actual = subset["Weekly_Sales"]

        predicted = subset["Baseline_Prediction"]

        metrics = calculate_metrics(
            actual,
            predicted
        )

        results[split] = metrics

        logger.info(
            "%s evaluation completed.",
            split
        )

    return results


# ============================================================
# 6. SAVE PREDICTIONS
# ============================================================

def save_predictions(df):

    logger.info("Saving baseline predictions...")

    prediction_columns = [
        "Date",
        "Store",
        "Dept",
        "Dataset_Split",
        "Weekly_Sales",
        "Baseline_Prediction"
    ]

    predictions = df[prediction_columns].copy()

    predictions.to_parquet(
        PREDICTION_FILE,
        index=False
    )

    logger.info(
        "Predictions saved: %s",
        PREDICTION_FILE
    )


# ============================================================
# 7. SAVE EVALUATION REPORT
# ============================================================

def save_report(results):

    report = {

        "project": (
            "Integrated Retail Analytics "
            "for Store Optimization"
        ),

        "model": "Naive Baseline Forecasting",

        "forecasting_method": (
            "Next week's sales equal "
            "the previous week's actual sales."
        ),

        "prediction_formula": (
            "Predicted Weekly Sales = Lag_1"
        ),

        "evaluation_metrics": results,

        "interpretation": {

            "MAE": (
                "Average absolute prediction error "
                "in sales units."
            ),

            "RMSE": (
                "Root mean squared prediction error. "
                "Penalizes large errors more heavily."
            ),

            "R2": (
                "Coefficient of determination."
            ),

            "WAPE_Percent": (
                "Weighted absolute percentage error."
            ),

            "Mean_Forecast_Bias": (
                "Positive indicates overprediction; "
                "negative indicates underprediction."
            )
        }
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
        "Evaluation report saved: %s",
        REPORT_FILE
    )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("INTEGRATED RETAIL ANALYTICS")

    print("PHASE 6: BASELINE FORECASTING")

    print("=" * 65)

    df = load_data()

    df = generate_baseline_predictions(df)

    results = evaluate_partitions(df)

    save_predictions(df)

    save_report(results)

    print("\n" + "=" * 65)

    print("BASELINE FORECASTING RESULTS")

    print("=" * 65)

    for split, metrics in results.items():

        print(f"\n{split.upper()}")

        print("-" * 40)

        for metric, value in metrics.items():

            if isinstance(value, float):

                print(f"{metric}: {value:,.4f}")

            else:

                print(f"{metric}: {value}")

    print("\n" + "=" * 65)

    print("BASELINE FORECASTING COMPLETED")

    print("=" * 65)

    print("\nOutput files:")

    print(REPORT_FILE)

    print(PREDICTION_FILE)

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()