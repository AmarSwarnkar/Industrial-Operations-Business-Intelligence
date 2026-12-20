from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error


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

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_tuned_model.joblib"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "explainability"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"

RANDOM_STATE = 42
PERMUTATION_REPEATS = 3

for directory in [OUTPUT_DIR, CHART_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. METRIC FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    errors = predicted - actual

    absolute_actual_sum = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(errors)) / absolute_actual_sum * 100
        if absolute_actual_sum != 0
        else None
    )

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "WAPE_Percent": float(wape) if wape is not None else None,
        "Mean_Forecast_Bias": float(np.mean(errors)),
        "Observations": int(len(actual)),
    }


# ============================================================
# 3. FEATURE PREPARATION
# ============================================================

def prepare_features(data, features, categorical_features,
                     category_mappings):

    X = data[features].copy()

    for column in categorical_features:

        X[column] = (
            X[column]
            .map(category_mappings[column])
            .fillna(-1)
            .astype(np.float32)
        )

    return X.astype(np.float32)


# ============================================================
# 4. CHART FORMATTING
# ============================================================

def save_chart(filename):

    plt.tight_layout()
    plt.savefig(
        CHART_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    print("=" * 75)
    print("XGBOOST MODEL EXPLAINABILITY AND ERROR ANALYSIS")
    print("=" * 75)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading tuned XGBoost model...")

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]
    categorical_features = bundle["categorical_features"]
    category_mappings = bundle["category_mappings"]

    # --------------------------------------------------------
    # Load validation dataset
    # --------------------------------------------------------

    print("\nLoading validation dataset...")

    data = pd.read_parquet(DATA_PATH)

    validation = (
        data.loc[data["Dataset_Split"] == "Validation"]
        .copy()
        .sort_values(["Date", "Store", "Dept"])
        .reset_index(drop=True)
    )

    if validation.empty:
        raise ValueError("Validation dataset is empty.")

    print(f"Validation observations: {len(validation):,}")

    X_validation = prepare_features(
        validation,
        features,
        categorical_features,
        category_mappings
    )

    y_validation = validation["Weekly_Sales"].astype(np.float64)

    # --------------------------------------------------------
    # Generate validation predictions
    # --------------------------------------------------------

    print("\nGenerating validation predictions...")

    predictions = model.predict(X_validation)

    residuals = predictions - y_validation.to_numpy()

    validation_metrics = calculate_metrics(
        y_validation,
        predictions
    )

    # ========================================================
    # 6. BUILT-IN XGBOOST FEATURE IMPORTANCE
    # ========================================================

    print("\nCalculating built-in feature importance...")

    importance_values = model.feature_importances_

    builtin_importance = pd.DataFrame({
        "Feature": features,
        "Importance": importance_values
    }).sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    builtin_importance.to_csv(
        REPORT_DIR / "xgboost_builtin_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(11, 8))

    top_builtin = builtin_importance.head(20).sort_values(
        "Importance"
    )

    plt.barh(
        top_builtin["Feature"],
        top_builtin["Importance"]
    )

    plt.title("Top 20 XGBoost Built-in Feature Importances")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")

    save_chart("01_builtin_feature_importance.png")

    # ========================================================
    # 7. PERMUTATION IMPORTANCE
    # ========================================================

    print("\nCalculating permutation importance...")
    print("This may take several minutes.")

    permutation_result = permutation_importance(
        estimator=model,
        X=X_validation,
        y=y_validation,
        scoring="neg_mean_absolute_error",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    permutation_df = pd.DataFrame({
        "Feature": features,
        "Importance_Mean": permutation_result.importances_mean,
        "Importance_Std": permutation_result.importances_std
    }).sort_values(
        "Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    permutation_df.to_csv(
        REPORT_DIR / "permutation_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(11, 8))

    top_permutation = permutation_df.head(20).sort_values(
        "Importance_Mean"
    )

    plt.barh(
        top_permutation["Feature"],
        top_permutation["Importance_Mean"],
        xerr=top_permutation["Importance_Std"]
    )

    plt.axvline(0, linestyle="--")

    plt.title("Top 20 Permutation Feature Importances")
    plt.xlabel("Increase in MAE After Permutation")
    plt.ylabel("Feature")

    save_chart("02_permutation_feature_importance.png")

    # ========================================================
    # 8. ACTUAL VS PREDICTED SALES
    # ========================================================

    print("\nCreating actual vs predicted chart...")

    plt.figure(figsize=(9, 7))

    plt.scatter(
        y_validation,
        predictions,
        alpha=0.15,
        s=8
    )

    minimum = min(y_validation.min(), predictions.min())
    maximum = max(y_validation.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.title("Actual vs Predicted Weekly Sales")
    plt.xlabel("Actual Weekly Sales")
    plt.ylabel("Predicted Weekly Sales")

    save_chart("03_actual_vs_predicted.png")

    # ========================================================
    # 9. RESIDUAL DISTRIBUTION
    # ========================================================

    print("\nCreating residual analysis charts...")

    plt.figure(figsize=(10, 6))

    plt.hist(
        residuals,
        bins=80,
        edgecolor="black"
    )

    plt.title("Forecast Residual Distribution")
    plt.xlabel("Forecast Error (Prediction - Actual)")
    plt.ylabel("Frequency")

    save_chart("04_residual_distribution.png")

    # --------------------------------------------------------
    # Residual vs predicted
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.15,
        s=8
    )

    plt.axhline(0, linestyle="--")

    plt.title("Residuals vs Predicted Sales")
    plt.xlabel("Predicted Weekly Sales")
    plt.ylabel("Forecast Error")

    save_chart("05_residuals_vs_predictions.png")

    # ========================================================
    # 10. ERROR ANALYSIS BY STORE
    # ========================================================

    print("\nCalculating store-level forecast errors...")

    error_data = validation[
        ["Date", "Store", "Dept"]
    ].copy()

    error_data["Actual_Weekly_Sales"] = y_validation.to_numpy()
    error_data["Predicted_Weekly_Sales"] = predictions
    error_data["Forecast_Error"] = residuals
    error_data["Absolute_Error"] = np.abs(residuals)

    store_errors = (
        error_data.groupby("Store")
        .apply(
            lambda group: pd.Series({
                "MAE": group["Absolute_Error"].mean(),
                "RMSE": np.sqrt(
                    np.mean(group["Forecast_Error"] ** 2)
                ),
                "Mean_Bias": group["Forecast_Error"].mean(),
                "Observations": len(group)
            }),
            include_groups=False
        )
        .reset_index()
        .sort_values("MAE", ascending=False)
    )

    store_errors.to_csv(
        REPORT_DIR / "store_level_error_analysis.csv",
        index=False
    )

    plt.figure(figsize=(12, 7))

    top_store_errors = store_errors.sort_values(
        "MAE",
        ascending=True
    )

    plt.barh(
        top_store_errors["Store"].astype(str),
        top_store_errors["MAE"]
    )

    plt.title("Forecast MAE by Store")
    plt.xlabel("Mean Absolute Error")
    plt.ylabel("Store")

    save_chart("06_store_level_forecast_error.png")

    # ========================================================
    # 11. ERROR ANALYSIS BY DEPARTMENT
    # ========================================================

    print("\nCalculating department-level forecast errors...")

    department_errors = (
        error_data.groupby("Dept")
        .apply(
            lambda group: pd.Series({
                "MAE": group["Absolute_Error"].mean(),
                "RMSE": np.sqrt(
                    np.mean(group["Forecast_Error"] ** 2)
                ),
                "Mean_Bias": group["Forecast_Error"].mean(),
                "Observations": len(group)
            }),
            include_groups=False
        )
        .reset_index()
        .sort_values("MAE", ascending=False)
    )

    department_errors.to_csv(
        REPORT_DIR / "department_level_error_analysis.csv",
        index=False
    )

    top_departments = department_errors.head(20).sort_values(
        "MAE",
        ascending=True
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_departments["Dept"].astype(str),
        top_departments["MAE"]
    )

    plt.title("Top 20 Departments by Forecast MAE")
    plt.xlabel("Mean Absolute Error")
    plt.ylabel("Department")

    save_chart("07_department_level_forecast_error.png")

    # ========================================================
    # 12. ERROR ANALYSIS BY STORE TYPE
    # ========================================================

    print("\nCalculating store-type forecast errors...")

    store_type_errors = (
        validation[["Type"]]
        .assign(
            Actual_Weekly_Sales=y_validation.to_numpy(),
            Predicted_Weekly_Sales=predictions,
            Forecast_Error=residuals,
            Absolute_Error=np.abs(residuals)
        )
        .groupby("Type")
        .apply(
            lambda group: pd.Series({
                "MAE": group["Absolute_Error"].mean(),
                "RMSE": np.sqrt(
                    np.mean(group["Forecast_Error"] ** 2)
                ),
                "Mean_Bias": group["Forecast_Error"].mean(),
                "Observations": len(group)
            }),
            include_groups=False
        )
        .reset_index()
    )

    store_type_errors.to_csv(
        REPORT_DIR / "store_type_error_analysis.csv",
        index=False
    )

    plt.figure(figsize=(8, 6))

    plt.bar(
        store_type_errors["Type"].astype(str),
        store_type_errors["MAE"]
    )

    plt.title("Forecast MAE by Store Type")
    plt.xlabel("Store Type")
    plt.ylabel("Mean Absolute Error")

    save_chart("08_store_type_forecast_error.png")

    # ========================================================
    # 13. ERROR ANALYSIS BY HOLIDAY STATUS
    # ========================================================

    print("\nCalculating holiday vs non-holiday errors...")

    holiday_errors = (
        validation.assign(
            Absolute_Error=np.abs(residuals),
            Forecast_Error=residuals
        )
        .groupby("IsHoliday")
        .apply(
            lambda group: pd.Series({
                "MAE": group["Absolute_Error"].mean(),
                "RMSE": np.sqrt(
                    np.mean(group["Forecast_Error"] ** 2)
                ),
                "Mean_Bias": group["Forecast_Error"].mean(),
                "Observations": len(group)
            }),
            include_groups=False
        )
        .reset_index()
    )

    holiday_errors.to_csv(
        REPORT_DIR / "holiday_error_analysis.csv",
        index=False
    )

    plt.figure(figsize=(8, 6))

    plt.bar(
        holiday_errors["IsHoliday"].astype(str),
        holiday_errors["MAE"]
    )

    plt.title("Forecast MAE: Holiday vs Non-Holiday")
    plt.xlabel("Is Holiday")
    plt.ylabel("Mean Absolute Error")

    save_chart("09_holiday_forecast_error.png")

    # ========================================================
    # 14. ERROR ANALYSIS BY DATE
    # ========================================================

    print("\nCalculating weekly error trends...")

    date_errors = (
        error_data.groupby("Date")
        .agg(
            MAE=("Absolute_Error", "mean"),
            RMSE=("Forecast_Error", lambda x: np.sqrt(np.mean(x ** 2))),
            Mean_Bias=("Forecast_Error", "mean"),
            Observations=("Forecast_Error", "size")
        )
        .reset_index()
        .sort_values("Date")
    )

    date_errors.to_csv(
        REPORT_DIR / "date_level_error_analysis.csv",
        index=False
    )

    plt.figure(figsize=(13, 6))

    plt.plot(
        date_errors["Date"],
        date_errors["MAE"],
        marker="o"
    )

    plt.title("Weekly Forecast MAE Over Validation Period")
    plt.xlabel("Date")
    plt.ylabel("Mean Absolute Error")
    plt.xticks(rotation=45)

    save_chart("10_weekly_forecast_error_trend.png")

    # ========================================================
    # 15. FEATURE IMPORTANCE GROUP ANALYSIS
    # ========================================================

    feature_groups = {
        "Lag and Rolling Sales": [
            "Lag_1",
            "Lag_2",
            "Lag_4",
            "Lag_13",
            "Rolling_Mean_4",
            "Rolling_Mean_13",
            "Rolling_Std_4"
        ],
        "Store and Department": [
            "Store",
            "Dept",
            "Type",
            "Size"
        ],
        "Calendar": [
            "Year",
            "Month",
            "Quarter",
            "WeekOfYear",
            "DayOfWeek",
            "IsHoliday"
        ]
    }

    group_importance = []

    for group_name, group_features in feature_groups.items():

        selected = permutation_df[
            permutation_df["Feature"].isin(group_features)
        ]

        group_importance.append({
            "Feature_Group": group_name,
            "Total_Permutation_Importance": float(
                selected["Importance_Mean"].sum()
            ),
            "Number_of_Features": int(len(selected))
        })

    group_importance_df = pd.DataFrame(group_importance)

    group_importance_df.to_csv(
        REPORT_DIR / "feature_group_importance.csv",
        index=False
    )

    # ========================================================
    # 16. CREATE SUMMARY REPORT
    # ========================================================

    print("\nGenerating explainability report...")

    report = {
        "project": "Integrated Retail Analytics for Store Optimization",
        "model": "Tuned XGBoost Regressor",
        "analysis_dataset": "Validation",
        "validation_period": {
            "start_date": str(validation["Date"].min().date()),
            "end_date": str(validation["Date"].max().date()),
            "observations": int(len(validation)),
            "unique_dates": int(validation["Date"].nunique())
        },
        "validation_metrics": validation_metrics,
        "permutation_importance_method": {
            "scoring": "Negative Mean Absolute Error",
            "repeats": PERMUTATION_REPEATS,
            "interpretation": (
                "Importance represents the increase in validation MAE "
                "after randomly permuting one feature. Larger positive "
                "values indicate greater predictive contribution. "
                "Negative values may indicate noise or sampling variation."
            )
        },
        "top_10_builtin_features": (
            builtin_importance.head(10).to_dict(orient="records")
        ),
        "top_10_permutation_features": (
            permutation_df.head(10).to_dict(orient="records")
        ),
        "feature_group_importance": (
            group_importance_df.to_dict(orient="records")
        ),
        "error_analysis_files": [
            "store_level_error_analysis.csv",
            "department_level_error_analysis.csv",
            "store_type_error_analysis.csv",
            "holiday_error_analysis.csv",
            "date_level_error_analysis.csv"
        ],
        "charts_generated": 10,
        "test_set_used": False,
        "execution_time_seconds": round(
            time.time() - start_time,
            2
        )
    }

    report_path = REPORT_DIR / "model_explainability_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    # ========================================================
    # 17. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("MODEL EXPLAINABILITY COMPLETED")
    print("=" * 75)

    print("\nTop 10 Permutation Features:")

    print(
        permutation_df.head(10).to_string(index=False)
    )

    print("\nFeature Group Importance:")

    print(
        group_importance_df.to_string(index=False)
    )

    print("\nValidation Metrics:")

    for metric, value in validation_metrics.items():
        print(f"{metric}: {value}")

    print("\nGenerated charts:", len(list(CHART_DIR.glob("*.png"))))
    print("\nReports saved to:", REPORT_DIR)
    print("Charts saved to:", CHART_DIR)

    print(
        f"\nExecution time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()