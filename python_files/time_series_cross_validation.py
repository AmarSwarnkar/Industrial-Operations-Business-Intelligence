"""
Expanding-window cross-validation for the retail XGBoost forecasting pipeline.

Protocol
--------
* Only rows assigned to the existing chronological TRAIN partition are used.
* Folds are created from unique weekly dates, never individual rows.
* Every store/department observation from a date belongs to the same fold.
* Each validation block follows its training window in time.
* Historical lag features in a validation week may contain actual sales from
  earlier weeks, including earlier validation weeks. This matches the project's
  explicitly stated one-week-ahead rolling protocol (actual prior-week sales
  are assumed available before the next forecast). It is NOT fixed-origin
  multi-step forecasting.
* This script reports CV stability only. It does not alter the selected model,
  overwrite validation/test predictions, or evaluate the test partition.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .xgboost_hyperparameter_tuning import (
        CONFIGURATIONS, FEATURES, TARGET, CATEGORICAL_FEATURES, prepare_features
    )
except ImportError:  # Support direct execution: python python_files/time_series_cross_validation.py
    from xgboost_hyperparameter_tuning import (
        CONFIGURATIONS, FEATURES, TARGET, CATEGORICAL_FEATURES, prepare_features
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "forecast_ready_dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "forecasting"
REPORT_PATH = OUTPUT_DIR / "expanding_window_cv_report.json"
FOLD_RESULTS_PATH = OUTPUT_DIR / "expanding_window_cv_fold_results.csv"

N_SPLITS = 4
MIN_TRAIN_FRACTION = 0.50
RANDOM_STATE = 42


def calculate_metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    actual_values = np.asarray(actual, dtype=np.float64)
    predictions = np.asarray(predicted, dtype=np.float64)
    errors = predictions - actual_values
    denominator = np.abs(actual_values).sum()
    return {
        "MAE": float(mean_absolute_error(actual_values, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predictions))),
        "R2": float(r2_score(actual_values, predictions)),
        "WAPE_Percent": (
            float(np.abs(errors).sum() / denominator * 100)
            if denominator else None
        ),
        "Mean_Forecast_Bias": float(errors.mean()),
        "Observations": int(len(actual_values)),
    }


def build_expanding_date_folds(
    dates: pd.Series,
    n_splits: int = N_SPLITS,
    min_train_fraction: float = MIN_TRAIN_FRACTION,
) -> list[dict]:
    """Build expanding windows over sorted unique dates."""
    unique_dates = np.array(sorted(pd.to_datetime(dates).dropna().unique()))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0 < min_train_fraction < 1:
        raise ValueError("min_train_fraction must be between 0 and 1.")

    initial_train_count = int(np.floor(len(unique_dates) * min_train_fraction))
    remaining_dates = unique_dates[initial_train_count:]
    if initial_train_count < 2 or len(remaining_dates) < n_splits:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for "
            f"{n_splits} expanding folds."
        )

    validation_blocks = [block for block in np.array_split(remaining_dates, n_splits) if len(block)]
    folds = []
    for fold_number, validation_dates in enumerate(validation_blocks, start=1):
        train_dates = unique_dates[unique_dates < validation_dates[0]]
        if not len(train_dates):
            raise ValueError(f"Fold {fold_number} has no training dates.")
        if train_dates.max() >= validation_dates.min():
            raise AssertionError("Temporal overlap detected between train and validation dates.")
        folds.append({
            "fold": fold_number,
            "train_dates": train_dates,
            "validation_dates": validation_dates,
        })
    return folds


def make_model(parameters: dict) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        **parameters,
        tree_method="hist",
        device="cpu",
        eval_metric="mae",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run the documented data preparation pipeline first."
        )

    data = pd.read_parquet(DATA_PATH)
    required = FEATURES + [TARGET, "Date", "Dataset_Split"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    train_data = data.loc[data["Dataset_Split"].eq("Train")].copy()
    if train_data.empty:
        raise ValueError("The Train partition is empty.")

    folds = build_expanding_date_folds(train_data["Date"])
    records = []
    pooled_values = {
        config["name"]: {"actual": [], "predicted": []}
        for config in CONFIGURATIONS
    }
    print(
        f"Running {len(CONFIGURATIONS)} configurations across {len(folds)} "
        f"date-grouped expanding folds ({len(train_data):,} train-partition rows)."
    )

    for config in CONFIGURATIONS:
        parameters = {key: value for key, value in config.items() if key != "name"}
        for fold in folds:
            train_mask = train_data["Date"].isin(fold["train_dates"])
            validation_mask = train_data["Date"].isin(fold["validation_dates"])
            fold_train = train_data.loc[train_mask].copy()
            fold_validation = train_data.loc[validation_mask].copy()

            if fold_train.empty or fold_validation.empty:
                raise ValueError(f"Fold {fold['fold']} produced an empty partition.")
            if fold_train["Date"].max() >= fold_validation["Date"].min():
                raise AssertionError("Fold chronology is invalid.")
            if set(fold_train["Date"].unique()) & set(fold_validation["Date"].unique()):
                raise AssertionError("A date appears in both sides of a fold.")

            x_train, x_validation, _ = prepare_features(
                fold_train[FEATURES], fold_validation[FEATURES]
            )
            y_train = fold_train[TARGET].astype(np.float32)
            y_validation = fold_validation[TARGET].astype(np.float32)

            model = make_model(parameters)
            fit_started = time.time()
            model.fit(x_train, y_train, verbose=False)
            fit_seconds = time.time() - fit_started
            predictions = model.predict(x_validation)
            metrics = calculate_metrics(y_validation, predictions)
            pooled_values[config["name"]]["actual"].append(
                y_validation.to_numpy(dtype=np.float64)
            )
            pooled_values[config["name"]]["predicted"].append(
                np.asarray(predictions, dtype=np.float64)
            )

            record = {
                "configuration": config["name"],
                "fold": fold["fold"],
                "train_start": str(fold_train["Date"].min().date()),
                "train_end": str(fold_train["Date"].max().date()),
                "validation_start": str(fold_validation["Date"].min().date()),
                "validation_end": str(fold_validation["Date"].max().date()),
                "train_unique_dates": int(fold_train["Date"].nunique()),
                "validation_unique_dates": int(fold_validation["Date"].nunique()),
                "train_observations": int(len(fold_train)),
                "validation_observations": int(len(fold_validation)),
                "fit_seconds": float(fit_seconds),
                **metrics,
            }
            records.append(record)
            print(
                f"{config['name']} | fold {fold['fold']} | "
                f"WAPE={metrics['WAPE_Percent']:.4f}% | "
                f"MAE={metrics['MAE']:.2f} | {fit_seconds:.1f}s"
            )

    fold_results = pd.DataFrame(records)
    fold_results.to_csv(FOLD_RESULTS_PATH, index=False)

    metric_names = [
        "MAE", "RMSE", "R2", "WAPE_Percent", "Mean_Forecast_Bias"
    ]
    summaries = []
    for config_name, group in fold_results.groupby("configuration", sort=False):
        summary = {
            "configuration": config_name,
            "folds_completed": int(len(group)),
            "total_validation_observations": int(group["Observations"].sum()),
        }
        for metric in metric_names:
            summary[f"{metric}_mean"] = float(group[metric].mean())
            summary[f"{metric}_std"] = float(group[metric].std(ddof=1))

        # Pooled metrics weight each observation once across all disjoint
        # validation windows; fold means separately describe window stability.
        actual_all = np.concatenate(pooled_values[config_name]["actual"])
        predicted_all = np.concatenate(pooled_values[config_name]["predicted"])
        summary["pooled_metrics"] = calculate_metrics(actual_all, predicted_all)
        summaries.append(summary)

    summaries.sort(
        key=lambda row: (
            row["pooled_metrics"]["WAPE_Percent"],
            row["pooled_metrics"]["MAE"],
        )
    )
    report = {
        "title": "Expanding-window cross-validation for XGBoost configurations",
        "status": "completed",
        "forecast_protocol": "one-week-ahead rolling; actual prior-week sales are assumed available",
        "partition_used": "Train only; existing Validation and Test partitions are not used",
        "fold_strategy": "expanding window over sorted unique dates; all observations on a date remain together",
        "n_splits": len(folds),
        "minimum_initial_train_fraction": MIN_TRAIN_FRACTION,
        "configuration_count": len(CONFIGURATIONS),
        "model_fit_count": int(len(records)),
        "selection_metric": "pooled WAPE across all disjoint CV validation observations; pooled MAE as tie-breaker",
        "stability_summary": "fold-level metric mean and sample standard deviation are reported alongside pooled metrics",
        "test_set_evaluated": False,
        "validation_partition_evaluated": False,
        "fold_results_csv": str(FOLD_RESULTS_PATH.relative_to(PROJECT_ROOT)),
        "runtime_seconds": float(time.time() - started),
        "configuration_summary": summaries,
        "fold_details": records,
        "interpretation_note": (
            "Pooled metrics aggregate all out-of-fold predictions so each observation contributes once; "
            "fold means and standard deviations describe variation across validation windows. "
            "They are not a substitute for the separately held-out validation and test results. "
            "This script does not automatically replace the existing selected model."
        ),
    }
    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nCV SUMMARY (sorted by pooled WAPE)")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nReport: {REPORT_PATH}")
    print(f"Fold metrics: {FOLD_RESULTS_PATH}")
    print(f"Total runtime: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
