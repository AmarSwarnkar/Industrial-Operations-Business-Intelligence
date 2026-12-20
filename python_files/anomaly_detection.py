from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered_data.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "anomaly_detection"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"

MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42

# Operational threshold for Isolation Forest.
# This is an assumed review threshold, not a known true
# anomaly prevalence in the retail dataset.
CONTAMINATION = 0.01

# Maximum observations used to fit Isolation Forest.
MAX_TRAINING_SAMPLE = 100_000

N_ESTIMATORS = 200

for directory in [
    OUTPUT_DIR,
    CHART_DIR,
    REPORT_DIR,
    MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def safe_float(value):

    if pd.isna(value):
        return None

    return float(value)


# ============================================================
# 3. GROUP-WISE IQR ANOMALY DETECTION
# ============================================================

def detect_iqr_anomalies(data):

    print("\nRunning group-wise IQR anomaly detection...")

    result = data.copy()

    grouping_columns = ["Store", "Dept"]

    grouped = result.groupby(
        grouping_columns
    )["Weekly_Sales"]

    q1 = grouped.transform(
        lambda x: x.quantile(0.25)
    )

    q3 = grouped.transform(
        lambda x: x.quantile(0.75)
    )

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    result["IQR_Lower_Bound"] = lower_bound
    result["IQR_Upper_Bound"] = upper_bound

    result["IQR_Anomaly"] = (
        (result["Weekly_Sales"] < lower_bound)
        |
        (result["Weekly_Sales"] > upper_bound)
    )

    result["IQR_Anomaly_Type"] = np.select(
        [
            result["Weekly_Sales"] < lower_bound,
            result["Weekly_Sales"] > upper_bound
        ],
        [
            "Unusually Low Sales",
            "Unusually High Sales"
        ],
        default="Normal"
    )

    result["IQR_Anomaly_Deviation"] = np.where(
        result["Weekly_Sales"] < lower_bound,
        lower_bound - result["Weekly_Sales"],
        np.where(
            result["Weekly_Sales"] > upper_bound,
            result["Weekly_Sales"] - upper_bound,
            0
        )
    )

    return result


# ============================================================
# 4. ISOLATION FOREST
# ============================================================

def detect_isolation_forest_anomalies(data):

    print("\nPreparing Isolation Forest features...")

    result = data.copy()

    candidate_features = [
        "Weekly_Sales",
        "Lag_1",
        "Lag_2",
        "Rolling_Mean_4",
        "Rolling_Std_4",
        "WeekOfYear",
        "IsHoliday",
        "Size"
    ]

    # Use only columns actually available in the dataset.
    features = [
        column
        for column in candidate_features
        if column in result.columns
    ]

    required_features = [
        "Weekly_Sales",
        "Lag_1",
        "Rolling_Mean_4"
    ]

    missing_required = [
        column
        for column in required_features
        if column not in features
    ]

    if missing_required:
        raise ValueError(
            f"Required Isolation Forest features missing: "
            f"{missing_required}"
        )

    print("Features used:", features)

    X = result[features].copy()

    # Convert boolean columns to numeric.
    for column in X.columns:

        if X[column].dtype == bool:
            X[column] = X[column].astype(int)

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Missing historical features are not fabricated.
    valid_mask = X.notna().all(axis=1)

    X_valid = X.loc[valid_mask].astype(np.float32)

    if len(X_valid) < 1000:
        raise ValueError(
            "Insufficient valid observations for Isolation Forest."
        )

    print(
        f"Valid observations: {len(X_valid):,}"
    )

    # --------------------------------------------------------
    # Fit on a reproducible sample for computational efficiency
    # --------------------------------------------------------

    if len(X_valid) > MAX_TRAINING_SAMPLE:

        X_training = X_valid.sample(
            n=MAX_TRAINING_SAMPLE,
            random_state=RANDOM_STATE
        )

    else:

        X_training = X_valid

    print(
        f"Isolation Forest training sample: "
        f"{len(X_training):,}"
    )

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        max_samples="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining Isolation Forest...")

    model.fit(X_training)

    # --------------------------------------------------------
    # Score every valid observation
    # --------------------------------------------------------

    print("Scoring observations...")

    predictions = model.predict(X_valid)

    anomaly_scores = model.decision_function(X_valid)

    result["IF_Anomaly"] = False
    result["IF_Anomaly_Score"] = np.nan

    result.loc[
        valid_mask,
        "IF_Anomaly"
    ] = predictions == -1

    result.loc[
        valid_mask,
        "IF_Anomaly_Score"
    ] = anomaly_scores

    # Lower decision-function scores indicate more unusual
    # observations relative to the fitted model.
    result["IF_Anomaly_Type"] = np.where(
        result["IF_Anomaly"],
        "Potential Anomaly",
        "Normal"
    )

    return result, model, features, len(X_training), int(valid_mask.sum())


# ============================================================
# 5. ANOMALY SUMMARY
# ============================================================

def create_anomaly_summary(data):

    total = len(data)

    iqr_count = int(data["IQR_Anomaly"].sum())
    if_count = int(data["IF_Anomaly"].sum())

    both_count = int(
        (
            data["IQR_Anomaly"]
            & data["IF_Anomaly"]
        ).sum()
    )

    either_count = int(
        (
            data["IQR_Anomaly"]
            | data["IF_Anomaly"]
        ).sum()
    )

    return {
        "total_observations": total,

        "iqr_anomalies": iqr_count,

        "iqr_anomaly_percentage": (
            iqr_count / total * 100
        ),

        "isolation_forest_anomalies": if_count,

        "isolation_forest_anomaly_percentage": (
            if_count / total * 100
        ),

        "detected_by_both_methods": both_count,

        "detected_by_either_method": either_count,

        "detected_by_both_percentage": (
            both_count / total * 100
        ),

        "negative_sales_observations": int(
            (data["Weekly_Sales"] < 0).sum()
        )
    }


# ============================================================
# 6. ANOMALY EXPORTS
# ============================================================

def export_anomaly_results(data):

    print("\nExporting anomaly results...")

    data.to_parquet(
        OUTPUT_DIR / "retail_anomaly_results.parquet",
        index=False
    )

    anomalies = data.loc[
        data["IQR_Anomaly"] | data["IF_Anomaly"]
    ].copy()

    anomalies = anomalies.sort_values(
        "Weekly_Sales",
        ascending=False
    )

    anomalies.to_csv(
        REPORT_DIR / "detected_anomalies.csv",
        index=False
    )

    iqr_anomalies = data.loc[
        data["IQR_Anomaly"]
    ].copy()

    iqr_anomalies.to_csv(
        REPORT_DIR / "iqr_anomalies.csv",
        index=False
    )

    isolation_anomalies = data.loc[
        data["IF_Anomaly"]
    ].copy()

    isolation_anomalies.to_csv(
        REPORT_DIR / "isolation_forest_anomalies.csv",
        index=False
    )

    return anomalies


# ============================================================
# 7. STORE-LEVEL ANOMALY ANALYSIS
# ============================================================

def create_store_anomaly_analysis(data):

    store_summary = (
        data.groupby("Store")
        .agg(
            Total_Observations=("Weekly_Sales", "size"),
            IQR_Anomalies=("IQR_Anomaly", "sum"),
            IF_Anomalies=("IF_Anomaly", "sum"),
            Average_Weekly_Sales=("Weekly_Sales", "mean")
        )
        .reset_index()
    )

    store_summary["IQR_Anomaly_Rate_Percent"] = (
        store_summary["IQR_Anomalies"]
        / store_summary["Total_Observations"]
        * 100
    )

    store_summary["IF_Anomaly_Rate_Percent"] = (
        store_summary["IF_Anomalies"]
        / store_summary["Total_Observations"]
        * 100
    )

    store_summary.to_csv(
        REPORT_DIR / "store_anomaly_summary.csv",
        index=False
    )

    return store_summary


# ============================================================
# 8. DEPARTMENT-LEVEL ANOMALY ANALYSIS
# ============================================================

def create_department_anomaly_analysis(data):

    department_summary = (
        data.groupby("Dept")
        .agg(
            Total_Observations=("Weekly_Sales", "size"),
            IQR_Anomalies=("IQR_Anomaly", "sum"),
            IF_Anomalies=("IF_Anomaly", "sum"),
            Average_Weekly_Sales=("Weekly_Sales", "mean")
        )
        .reset_index()
    )

    department_summary["IQR_Anomaly_Rate_Percent"] = (
        department_summary["IQR_Anomalies"]
        / department_summary["Total_Observations"]
        * 100
    )

    department_summary["IF_Anomaly_Rate_Percent"] = (
        department_summary["IF_Anomalies"]
        / department_summary["Total_Observations"]
        * 100
    )

    department_summary.to_csv(
        REPORT_DIR / "department_anomaly_summary.csv",
        index=False
    )

    return department_summary


# ============================================================
# 9. VISUALIZATIONS
# ============================================================

def create_visualizations(data, store_summary, department_summary):

    print("\nCreating anomaly visualizations...")

    # --------------------------------------------------------
    # 1. Weekly sales distribution
    # --------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.hist(
        data["Weekly_Sales"],
        bins=100,
        edgecolor="black"
    )

    plt.title("Weekly Sales Distribution")
    plt.xlabel("Weekly Sales")
    plt.ylabel("Frequency")

    save_chart("01_weekly_sales_distribution.png")

    # --------------------------------------------------------
    # 2. IQR anomaly counts
    # --------------------------------------------------------

    iqr_counts = data["IQR_Anomaly_Type"].value_counts()

    plt.figure(figsize=(9, 6))

    plt.bar(
        iqr_counts.index,
        iqr_counts.values
    )

    plt.title("IQR Anomaly Classification")
    plt.xlabel("Anomaly Category")
    plt.ylabel("Number of Observations")
    plt.xticks(rotation=15)

    save_chart("02_iqr_anomaly_counts.png")

    # --------------------------------------------------------
    # 3. Isolation Forest anomaly counts
    # --------------------------------------------------------

    if_counts = data["IF_Anomaly_Type"].value_counts()

    plt.figure(figsize=(8, 6))

    plt.bar(
        if_counts.index,
        if_counts.values
    )

    plt.title("Isolation Forest Anomaly Classification")
    plt.xlabel("Classification")
    plt.ylabel("Number of Observations")

    save_chart("03_isolation_forest_counts.png")

    # --------------------------------------------------------
    # 4. IQR anomaly scatter
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    normal = data.loc[
        ~data["IQR_Anomaly"]
    ]

    anomalous = data.loc[
        data["IQR_Anomaly"]
    ]

    plt.scatter(
        normal["Date"],
        normal["Weekly_Sales"],
        alpha=0.08,
        s=5,
        label="Normal"
    )

    plt.scatter(
        anomalous["Date"],
        anomalous["Weekly_Sales"],
        alpha=0.6,
        s=10,
        label="IQR Anomaly"
    )

    plt.title("Weekly Sales with IQR Anomalies")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.legend()

    save_chart("04_iqr_anomalies_over_time.png")

    # --------------------------------------------------------
    # 5. Isolation Forest anomaly scatter
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    normal = data.loc[
        ~data["IF_Anomaly"]
    ]

    anomalous = data.loc[
        data["IF_Anomaly"]
    ]

    plt.scatter(
        normal["Date"],
        normal["Weekly_Sales"],
        alpha=0.08,
        s=5,
        label="Normal"
    )

    plt.scatter(
        anomalous["Date"],
        anomalous["Weekly_Sales"],
        alpha=0.6,
        s=10,
        label="Potential Anomaly"
    )

    plt.title("Weekly Sales with Isolation Forest Anomalies")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.legend()

    save_chart("05_isolation_forest_anomalies_over_time.png")

    # --------------------------------------------------------
    # 6. Store anomaly rates
    # --------------------------------------------------------

    store_plot = store_summary.sort_values(
        "IQR_Anomaly_Rate_Percent",
        ascending=True
    )

    plt.figure(figsize=(12, 8))

    plt.barh(
        store_plot["Store"].astype(str),
        store_plot["IQR_Anomaly_Rate_Percent"]
    )

    plt.title("IQR Anomaly Rate by Store")
    plt.xlabel("Anomaly Rate (%)")
    plt.ylabel("Store")

    save_chart("06_store_anomaly_rates.png")

    # --------------------------------------------------------
    # 7. Department anomaly rates
    # --------------------------------------------------------

    department_plot = department_summary.nlargest(
        20,
        "IQR_Anomaly_Rate_Percent"
    ).sort_values(
        "IQR_Anomaly_Rate_Percent"
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        department_plot["Dept"].astype(str),
        department_plot["IQR_Anomaly_Rate_Percent"]
    )

    plt.title("Top 20 Department IQR Anomaly Rates")
    plt.xlabel("Anomaly Rate (%)")
    plt.ylabel("Department")

    save_chart("07_department_anomaly_rates.png")

    # --------------------------------------------------------
    # 8. Actual sales vs Isolation Forest score
    # --------------------------------------------------------

    valid = data.dropna(
        subset=["IF_Anomaly_Score"]
    )

    sample = valid.sample(
        n=min(20_000, len(valid)),
        random_state=RANDOM_STATE
    )

    plt.figure(figsize=(10, 7))

    plt.scatter(
        sample["Weekly_Sales"],
        sample["IF_Anomaly_Score"],
        alpha=0.3,
        s=8
    )

    plt.title("Weekly Sales vs Isolation Forest Anomaly Score")
    plt.xlabel("Weekly Sales")
    plt.ylabel("Isolation Forest Decision Score")

    save_chart("08_sales_vs_isolation_forest_score.png")


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    print("=" * 75)
    print("RETAIL SALES ANOMALY DETECTION")
    print("=" * 75)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading feature-engineered retail dataset...")

    data = pd.read_parquet(DATA_PATH)

    print("Dataset shape:", data.shape)

    print(
        "Date range:",
        data["Date"].min(),
        "to",
        data["Date"].max()
    )

    print("Stores:", data["Store"].nunique())
    print("Departments:", data["Dept"].nunique())

    # --------------------------------------------------------
    # IQR detection
    # --------------------------------------------------------

    data = detect_iqr_anomalies(data)

    # --------------------------------------------------------
    # Isolation Forest
    # --------------------------------------------------------

    (
        data,
        isolation_model,
        isolation_features,
        training_sample_size,
        scored_observations
    ) = detect_isolation_forest_anomalies(data)

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = MODEL_DIR / "isolation_forest_anomaly_model.joblib"

    joblib.dump(
        {
            "model": isolation_model,
            "features": isolation_features,
            "contamination": CONTAMINATION,
            "random_state": RANDOM_STATE
        },
        model_path
    )

    print("\nIsolation Forest model saved.")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = create_anomaly_summary(data)

    store_summary = create_store_anomaly_analysis(data)

    department_summary = create_department_anomaly_analysis(data)

    # --------------------------------------------------------
    # Export anomaly results
    # --------------------------------------------------------

    anomalies = export_anomaly_results(data)

    # --------------------------------------------------------
    # Visualizations
    # --------------------------------------------------------

    create_visualizations(
        data,
        store_summary,
        department_summary
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {
        "project": "Integrated Retail Analytics for Store Optimization",

        "analysis": "Retail Sales Anomaly Detection",

        "dataset": {
            "observations": int(len(data)),
            "stores": int(data["Store"].nunique()),
            "departments": int(data["Dept"].nunique()),
            "start_date": str(data["Date"].min().date()),
            "end_date": str(data["Date"].max().date())
        },

        "iqr_method": {
            "method": "Store-Department Group-wise IQR",
            "lower_threshold": "Q1 - 1.5 * IQR",
            "upper_threshold": "Q3 + 1.5 * IQR",
            "anomalies_detected": summary["iqr_anomalies"],
            "anomaly_percentage": summary["iqr_anomaly_percentage"]
        },

        "isolation_forest": {
            "contamination_parameter": CONTAMINATION,
            "estimators": N_ESTIMATORS,
            "features": isolation_features,
            "training_sample_size": training_sample_size,
            "scored_observations": scored_observations,
            "anomalies_detected": summary[
                "isolation_forest_anomalies"
            ],
            "anomaly_percentage": summary[
                "isolation_forest_anomaly_percentage"
            ]
        },

        "method_comparison": {
            "detected_by_both": summary["detected_by_both_methods"],
            "detected_by_either": summary["detected_by_either_method"],
            "both_method_percentage": summary[
                "detected_by_both_percentage"
            ]
        },

        "negative_sales_observations": summary[
            "negative_sales_observations"
        ],

        "interpretation_limitations": [
            "Detected anomalies are statistical flags, not confirmed business errors.",
            "IQR thresholds are calculated separately for each Store-Department series.",
            "IQR uses the full historical series and does not account explicitly for seasonality or trend.",
            "Isolation Forest contamination is a user-selected operational threshold, not an estimated true anomaly prevalence.",
            "Isolation Forest is fitted on a reproducible random sample and scores all eligible observations.",
            "Rows with missing required historical features are not scored by Isolation Forest.",
            "Negative sales may represent returns or accounting adjustments and are retained.",
            "Anomalies require business review before corrective action."
        ],

        "test_set_used": False,

        "execution_time_seconds": round(
            time.time() - start_time,
            2
        )
    }

    report_path = REPORT_DIR / "anomaly_detection_report.json"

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
    # Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("ANOMALY DETECTION COMPLETED")
    print("=" * 75)

    print("\nIQR anomalies:", summary["iqr_anomalies"])

    print(
        "IQR anomaly percentage:",
        f"{summary['iqr_anomaly_percentage']:.2f}%"
    )

    print(
        "\nIsolation Forest anomalies:",
        summary["isolation_forest_anomalies"]
    )

    print(
        "Isolation Forest anomaly percentage:",
        f"{summary['isolation_forest_anomaly_percentage']:.2f}%"
    )

    print(
        "\nDetected by both methods:",
        summary["detected_by_both_methods"]
    )

    print(
        "Detected by either method:",
        summary["detected_by_either_method"]
    )

    print(
        "\nNegative sales observations:",
        summary["negative_sales_observations"]
    )

    print("\nGenerated charts:", len(list(CHART_DIR.glob("*.png"))))

    print("\nReport:", report_path)

    print("\nAnomaly model:", model_path)

    print(
        "\nExecution time:",
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()