# ============================================================
# PHASE 17: INTEGRATED BUSINESS RECOMMENDATIONS
# ============================================================
# Project:
# Integrated Retail Analytics for Store Optimization
#
# Objective:
# Convert analytical findings into evidence-based retail
# recommendations by integrating:
#
# 1. Sales performance
# 2. Department performance
# 3. Holiday sales behavior
# 4. Forecasting performance
# 5. Anomaly detection
# 6. Structural store segmentation
# 7. Behavioral store segmentation
# 8. Sensitivity analysis
#
# Outputs:
# - Comprehensive Markdown business report
# - Machine-readable JSON report
# - Supporting CSV summary tables
#
# Important:
# Recommendations are based on historical observational data.
# They do not establish causality or guarantee financial gains.
# ============================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "integrated_retail_data.parquet"
)

FORECAST_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "final_model_evaluation_report.json"
)

ANOMALY_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "anomaly_detection"
    / "reports"
    / "anomaly_detection_report.json"
)

STRUCTURAL_ASSIGNMENTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "store_segmentation"
    / "reports"
    / "store_cluster_assignments.csv"
)

BEHAVIORAL_ASSIGNMENTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_store_segmentation"
    / "reports"
    / "behavioral_store_cluster_assignments.csv"
)

SENSITIVITY_REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_segmentation_sensitivity"
    / "reports"
    / "behavioral_sensitivity_report.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "business_recommendations"
)

REPORT_DIR = OUTPUT_DIR / "reports"
TABLE_DIR = OUTPUT_DIR / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def load_json(path):
    """Load a JSON report if it exists."""

    if not path.exists():
        print(f"WARNING: Report not found: {path}")
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as error:
        print(f"WARNING: Could not read {path}: {error}")
        return {}


def load_csv(path):
    """Load a CSV report if it exists."""

    if not path.exists():
        print(f"WARNING: CSV not found: {path}")
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception as error:
        print(f"WARNING: Could not read {path}: {error}")
        return pd.DataFrame()


def safe_float(value, default=None):
    """Convert a value to float safely."""

    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return default

    except (TypeError, ValueError):
        return default


def format_number(value, decimals=2):
    """Format numerical values for the report."""

    if value is None:
        return "Not available"

    try:
        return f"{float(value):,.{decimals}f}"

    except (TypeError, ValueError):
        return "Not available"

def format_metric(key, value):
    """Format forecast metrics according to their meaning."""

    if value is None:
        return "Not available"

    if key == "WAPE":
        return f"{float(value):.2f}%"

    if key == "R2":
        return f"{float(value):.4f}"

    if key == "Observations":
        return f"{int(value):,}"

    return format_number(value, decimals=2)


def save_csv(dataframe, filename):
    """Save a DataFrame to the tables directory."""

    if not dataframe.empty:
        dataframe.to_csv(
            TABLE_DIR / filename,
            index=False
        )


# ============================================================
# 3. LOAD INTEGRATED RETAIL DATA
# ============================================================

print("\n" + "=" * 70)
print("PHASE 17: INTEGRATED BUSINESS RECOMMENDATIONS")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Integrated dataset not found: {DATA_PATH}"
    )

df = pd.read_parquet(DATA_PATH)

required_columns = [
    "Store",
    "Dept",
    "Date",
    "Weekly_Sales",
    "IsHoliday",
    "Type",
    "Size"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required dataset columns are missing: {missing_columns}"
    )

df["Date"] = pd.to_datetime(df["Date"])

df["Weekly_Sales"] = pd.to_numeric(
    df["Weekly_Sales"],
    errors="coerce"
)

df["IsHoliday"] = df["IsHoliday"].astype(bool)

df = df.dropna(
    subset=["Store", "Dept", "Date", "Weekly_Sales"]
).copy()

print("\nIntegrated dataset loaded successfully.")

print("Rows:", len(df))
print("Stores:", df["Store"].nunique())
print("Departments:", df["Dept"].nunique())
print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())


# ============================================================
# 4. LOAD EXISTING ANALYTICAL REPORTS
# ============================================================

forecast_report = load_json(FORECAST_REPORT_PATH)
anomaly_report = load_json(ANOMALY_REPORT_PATH)
sensitivity_report = load_json(SENSITIVITY_REPORT_PATH)

structural_assignments = load_csv(
    STRUCTURAL_ASSIGNMENTS_PATH
)

behavioral_assignments = load_csv(
    BEHAVIORAL_ASSIGNMENTS_PATH
)

print("\nExisting analytical reports loaded.")


# ============================================================
# 5. STORE PERFORMANCE ANALYSIS
# ============================================================

store_performance = (
    df.groupby(["Store", "Type", "Size"], as_index=False)
    .agg(
        Total_Sales=("Weekly_Sales", "sum"),
        Average_Weekly_Sales=("Weekly_Sales", "mean"),
        Median_Weekly_Sales=("Weekly_Sales", "median"),
        Sales_Std=("Weekly_Sales", "std"),
        Department_Count=("Dept", "nunique"),
        Observation_Count=("Weekly_Sales", "count")
    )
)

store_performance["Sales_CV"] = (
    store_performance["Sales_Std"]
    / store_performance["Average_Weekly_Sales"].abs()
)

store_performance["Sales_Per_Size"] = (
    store_performance["Average_Weekly_Sales"]
    / store_performance["Size"]
)

store_performance = store_performance.replace(
    [np.inf, -np.inf],
    np.nan
)

store_performance = store_performance.sort_values(
    "Total_Sales",
    ascending=False
)

save_csv(
    store_performance,
    "store_performance_summary.csv"
)

top_stores = store_performance.head(10).copy()

bottom_stores = store_performance.tail(10).copy()


# ============================================================
# 6. DEPARTMENT PERFORMANCE ANALYSIS
# ============================================================

department_performance = (
    df.groupby("Dept", as_index=False)
    .agg(
        Total_Sales=("Weekly_Sales", "sum"),
        Average_Weekly_Sales=("Weekly_Sales", "mean"),
        Median_Weekly_Sales=("Weekly_Sales", "median"),
        Store_Count=("Store", "nunique"),
        Observation_Count=("Weekly_Sales", "count")
    )
    .sort_values(
        "Total_Sales",
        ascending=False
    )
)

department_performance["Sales_Share_Pct"] = (
    department_performance["Total_Sales"]
    / department_performance["Total_Sales"].sum()
    * 100
)

save_csv(
    department_performance,
    "department_performance_summary.csv"
)

top_departments = department_performance.head(15).copy()

bottom_departments = department_performance.tail(15).copy()


# ============================================================
# 7. HOLIDAY PERFORMANCE ANALYSIS
# ============================================================

holiday_performance = (
    df.groupby("IsHoliday")
    .agg(
        Average_Weekly_Sales=("Weekly_Sales", "mean"),
        Median_Weekly_Sales=("Weekly_Sales", "median"),
        Total_Sales=("Weekly_Sales", "sum"),
        Observation_Count=("Weekly_Sales", "count")
    )
    .reset_index()
)

holiday_values = holiday_performance.set_index("IsHoliday")

holiday_mean = safe_float(
    holiday_values.loc[True, "Average_Weekly_Sales"]
    if True in holiday_values.index
    else None
)

nonholiday_mean = safe_float(
    holiday_values.loc[False, "Average_Weekly_Sales"]
    if False in holiday_values.index
    else None
)

holiday_uplift_pct = None

if (
    holiday_mean is not None
    and nonholiday_mean is not None
    and nonholiday_mean != 0
):

    holiday_uplift_pct = (
        (holiday_mean - nonholiday_mean)
        / abs(nonholiday_mean)
        * 100
    )

save_csv(
    holiday_performance,
    "holiday_performance_summary.csv"
)


# ============================================================
# 8. STORE-LEVEL HOLIDAY RESPONSE
# ============================================================

store_holiday = (
    df.groupby(["Store", "IsHoliday"])["Weekly_Sales"]
    .mean()
    .unstack()
    .reset_index()
)

if False in store_holiday.columns and True in store_holiday.columns:

    store_holiday = store_holiday.rename(
        columns={
            False: "NonHoliday_Average_Sales",
            True: "Holiday_Average_Sales"
        }
    )

    store_holiday["Holiday_Uplift_Pct"] = (
        (
            store_holiday["Holiday_Average_Sales"]
            - store_holiday["NonHoliday_Average_Sales"]
        )
        / store_holiday["NonHoliday_Average_Sales"].abs()
        * 100
    )

    store_holiday = store_holiday.replace(
        [np.inf, -np.inf],
        np.nan
    )

else:

    store_holiday["Holiday_Uplift_Pct"] = np.nan

save_csv(
    store_holiday,
    "store_holiday_response.csv"
)


# ============================================================
# 9. DEPARTMENT-LEVEL HOLIDAY RESPONSE
# ============================================================

department_holiday = (
    df.groupby(["Dept", "IsHoliday"])["Weekly_Sales"]
    .mean()
    .unstack()
    .reset_index()
)

if False in department_holiday.columns and True in department_holiday.columns:

    department_holiday = department_holiday.rename(
        columns={
            False: "NonHoliday_Average_Sales",
            True: "Holiday_Average_Sales"
        }
    )

    department_holiday["Holiday_Uplift_Pct"] = (
        (
            department_holiday["Holiday_Average_Sales"]
            - department_holiday["NonHoliday_Average_Sales"]
        )
        / department_holiday["NonHoliday_Average_Sales"].abs()
        * 100
    )

    department_holiday = department_holiday.replace(
        [np.inf, -np.inf],
        np.nan
    )

else:

    department_holiday["Holiday_Uplift_Pct"] = np.nan

save_csv(
    department_holiday,
    "department_holiday_response.csv"
)


# ============================================================
# 10. NEGATIVE AND ZERO SALES ANALYSIS
# ============================================================

negative_sales_count = int(
    (df["Weekly_Sales"] < 0).sum()
)

zero_sales_count = int(
    (df["Weekly_Sales"] == 0).sum()
)

positive_sales_count = int(
    (df["Weekly_Sales"] > 0).sum()
)

negative_sales_pct = (
    negative_sales_count / len(df) * 100
)

zero_sales_pct = (
    zero_sales_count / len(df) * 100
)


# ============================================================
# 11. MARKDOWN ANALYSIS — STORE-WEEK LEVEL
# ============================================================

markdown_columns = [
    column
    for column in [
        "MarkDown1",
        "MarkDown2",
        "MarkDown3",
        "MarkDown4",
        "MarkDown5"
    ]
    if column in df.columns
]

# Markdown variables are store-week attributes.
# Calculate missingness once per Store-Date rather than
# repeatedly across department-level observations.

store_week_markdown = (
    df[["Store", "Date"] + markdown_columns]
    .drop_duplicates(subset=["Store", "Date"])
    .copy()
)

markdown_summary = []

for column in markdown_columns:

    values = pd.to_numeric(
        store_week_markdown[column],
        errors="coerce"
    )

    markdown_summary.append(
        {
            "Markdown_Feature": column,
            "Analysis_Level": "Unique Store-Date",
            "Total_Store_Week_Records": int(len(values)),
            "Non_Missing_Count": int(values.notna().sum()),
            "Missing_Count": int(values.isna().sum()),
            "Missing_Pct": float(values.isna().mean() * 100),
            "Mean_Observed_Value": safe_float(values.mean()),
            "Median_Observed_Value": safe_float(values.median()),
            "Negative_Value_Count": int((values < 0).sum())
        }
    )

markdown_summary_df = pd.DataFrame(markdown_summary)

save_csv(
    markdown_summary_df,
    "markdown_data_quality_summary.csv"
)

print(
    "\nMarkdown missingness calculated at unique Store-Date level."
)

print(
    "Store-week records:",
    len(store_week_markdown)
)

# ============================================================
# 12. ANOMALY DETECTION FINDINGS
# ============================================================

anomaly_csv_path = (
    PROJECT_ROOT
    / "outputs"
    / "anomaly_detection"
    / "reports"
    / "detected_anomalies.csv"
)

anomaly_data = load_csv(anomaly_csv_path)

anomaly_count = len(anomaly_data)

anomaly_pct = (
    anomaly_count / len(df) * 100
    if len(df) > 0
    else 0
)

anomaly_summary = {
    "Total_Observations": int(len(df)),
    "Detected_Anomalies": int(anomaly_count),
    "Detected_Anomaly_Pct": float(anomaly_pct),
    "Negative_Sales_Observations": negative_sales_count
}


# ============================================================
# 13. FORECASTING PERFORMANCE
# ============================================================

forecast_metrics = {}
baseline_metrics = {}
forecast_comparison = {}

if forecast_report:

    evaluation = forecast_report.get(
        "evaluation_metrics", {}
    )

    baseline = forecast_report.get(
        "baseline_test_metrics", {}
    )

    comparison = forecast_report.get(
        "baseline_comparison", {}
    )

    if evaluation:

        forecast_metrics = {
            "MAE": evaluation.get("MAE"),
            "RMSE": evaluation.get("RMSE"),
            "R2": evaluation.get("R2"),
            "WAPE": evaluation.get("WAPE_Percent"),
            "Mean_Bias": evaluation.get("Mean_Forecast_Bias"),
            "Observations": evaluation.get("Observations")
        }

        baseline_metrics = {
            "MAE": baseline.get("MAE"),
            "RMSE": baseline.get("RMSE"),
            "R2": baseline.get("R2"),
            "WAPE": baseline.get("WAPE_Percent"),
            "Mean_Bias": baseline.get("Mean_Forecast_Bias"),
            "Observations": baseline.get("Observations")
        }

        forecast_comparison = comparison

        print("\nForecast test metrics extracted successfully.")

    else:

        print(
            "\nWARNING: evaluation_metrics not found "
            "in forecasting report."
        )

else:

    print("\nWARNING: Forecasting report is unavailable.")
# ============================================================
# 14. STRUCTURAL SEGMENTATION SUMMARY
# ============================================================

structural_summary = {}

if (
    not structural_assignments.empty
    and "Store" in structural_assignments.columns
):

    possible_structural_cluster_columns = [
        "Cluster",
        "Store_Cluster",
        "Cluster_Label"
    ]

    cluster_column = next(
        (
            column
            for column in possible_structural_cluster_columns
            if column in structural_assignments.columns
        ),
        None
    )

    if cluster_column:

        structural_summary = (
            structural_assignments[cluster_column]
            .value_counts()
            .sort_index()
            .to_dict()
        )

    else:

        print(
            "\nWARNING: Structural cluster column not identified."
        )


# ============================================================
# 15. BEHAVIORAL SEGMENTATION SUMMARY
# ============================================================

behavioral_summary = {}

if (
    not behavioral_assignments.empty
    and "Behavioral_Cluster" in behavioral_assignments.columns
):

    behavioral_summary = (
        behavioral_assignments["Behavioral_Cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )


# ============================================================
# 16. SENSITIVITY ANALYSIS SUMMARY
# ============================================================

sensitivity_summary = {
    "Selected_K": sensitivity_report.get("selected_k"),
    "Silhouette_Score": sensitivity_report.get(
        "selected_silhouette_score"
    ),
    "Adjusted_Rand_Index": sensitivity_report.get(
        "adjusted_rand_index"
    )
}


# ============================================================
# 17. GENERATE EVIDENCE-BASED RECOMMENDATIONS
# ============================================================

recommendations = []


def add_recommendation(
    area,
    finding,
    recommendation,
    priority,
    evidence,
    limitation
):

    recommendations.append(
        {
            "Business_Area": area,
            "Finding": finding,
            "Recommended_Action": recommendation,
            "Priority": priority,
            "Evidence": evidence,
            "Limitation": limitation
        }
    )


# Recommendation 1: Demand forecasting

# Recommendation 1: Demand forecasting

if forecast_metrics:

    mae = forecast_metrics.get("MAE")
    wape = forecast_metrics.get("WAPE")
    r2 = forecast_metrics.get("R2")
    observations = forecast_metrics.get("Observations")

    evidence_parts = []

    if mae is not None:
        evidence_parts.append(
            f"Test MAE: {format_number(mae)}"
        )

    if wape is not None:
        evidence_parts.append(
            f"Test WAPE: {format_number(wape)}%"
        )

    if r2 is not None:
        evidence_parts.append(
            f"Test R²: {format_number(r2, 4)}"
        )

    if observations is not None:
        evidence_parts.append(
            f"Test observations: {int(observations):,}"
        )

    evidence = "; ".join(evidence_parts)

    improvement = forecast_comparison.get(
        "WAPE_Improvement_Percent"
    )

    if improvement is None:
        improvement = forecast_comparison.get(
            "MAE_Improvement_Percent"
        )

    if improvement is not None:
        evidence += (
            f"; baseline improvement: "
            f"{format_number(improvement)}%"
        )

    add_recommendation(
        area="Demand Forecasting",
        finding=(
            "The selected XGBoost model provides "
            "one-week-ahead demand predictions."
        ),
        recommendation=(
            "Pilot weekly department-level forecasting for "
            "replenishment planning. Compare forecast quantities "
            "with actual sales and review forecast errors regularly."
        ),
        priority="High",
        evidence=evidence,
        limitation=(
            "The evaluation uses rolling one-week-ahead predictions "
            "with actual previous-week sales. It is not a fixed-origin "
            "multiweek forecast. Historical performance does not "
            "guarantee future accuracy."
        )
    )

else:

    add_recommendation(
        area="Demand Forecasting",
        finding="Forecast metrics were not automatically extracted.",
        recommendation=(
            "Review the final forecasting evaluation report before "
            "using predictions for operational inventory decisions."
        ),
        priority="High",
        evidence=(
            "Forecast report exists but its metric schema "
            "was not identified."
        ),
        limitation="Forecast metrics require manual verification."
    )

# Recommendation 2: Inventory and replenishment

add_recommendation(
    area="Inventory Planning",
    finding=(
        "Previous-week sales are a highly informative predictor "
        "in the selected forecasting model."
    ),
    recommendation=(
        "Use recent sales history as an input to weekly replenishment "
        "planning. Combine forecasts with inventory-on-hand, supplier "
        "lead times, stockout records, and safety-stock policies before "
        "placing orders."
    ),
    priority="High",
    evidence=(
        "Phase 12 permutation importance identified Lag_1 as the "
        "strongest validation predictor."
    ),
    limitation=(
        "The dataset does not include inventory-on-hand, purchase "
        "orders, stockouts, or supplier lead times. Forecasted sales "
        "alone cannot determine optimal order quantities."
    )
)


# Recommendation 3: Holiday planning

if holiday_uplift_pct is not None:

    holiday_finding = (
        f"Average weekly sales during holiday observations were "
        f"{holiday_uplift_pct:.2f}% different from non-holiday "
        f"observations."
    )

    holiday_action = (
        "Use holiday periods as a planning signal. Examine store-level "
        "and department-level holiday response before allocating "
        "additional inventory, staffing, and promotional budgets."
    )

else:

    holiday_finding = (
        "Holiday and non-holiday sales comparisons could not be calculated."
    )

    holiday_action = (
        "Validate holiday indicators and sales observations before "
        "using holiday-based planning."
    )

add_recommendation(
    area="Holiday Planning",
    finding=holiday_finding,
    recommendation=holiday_action,
    priority="High",
    evidence=(
        "Calculated from observed Weekly_Sales grouped by IsHoliday."
    ),
    limitation=(
        "This is an observational comparison. Holiday and non-holiday "
        "weeks differ in calendar timing and other conditions. "
        "The difference does not establish a causal holiday effect."
    )
)


# Recommendation 4: Store-level performance

top_store_id = (
    int(store_performance.iloc[0]["Store"])
    if not store_performance.empty
    else None
)

bottom_store_id = (
    int(store_performance.iloc[-1]["Store"])
    if not store_performance.empty
    else None
)

add_recommendation(
    area="Store Performance",
    finding=(
        f"Store {top_store_id} has the highest observed cumulative "
        f"sales, while Store {bottom_store_id} has the lowest."
        if top_store_id is not None
        else "Store performance could not be ranked."
    ),
    recommendation=(
        "Investigate differences in department mix, store size, "
        "sales trends, and holiday response. Use the findings to "
        "identify practices that may be transferable across stores."
    ),
    priority="Medium",
    evidence=(
        "Store-level cumulative sales and average weekly sales "
        "were calculated from the integrated dataset."
    ),
    limitation=(
        "Cumulative sales are affected by observation coverage, "
        "store size, and department composition. They are not "
        "equivalent to profitability or productivity."
    )
)


# Recommendation 5: Department performance

top_department_id = (
    int(department_performance.iloc[0]["Dept"])
    if not department_performance.empty
    else None
)

add_recommendation(
    area="Department Optimization",
    finding=(
        f"Department {top_department_id} has the highest observed "
        f"cumulative sales."
        if top_department_id is not None
        else "Department performance could not be ranked."
    ),
    recommendation=(
        "Prioritize high-sales departments for detailed replenishment "
        "and demand planning. Investigate lower-sales departments "
        "using their store coverage, seasonality, and sales trends "
        "before considering assortment changes."
    ),
    priority="High",
    evidence=(
        "Department-level cumulative sales and sales shares "
        "were calculated from the integrated dataset."
    ),
    limitation=(
        "Sales volume alone does not measure gross margin, "
        "contribution, inventory turnover, or profitability."
    )
)


# Recommendation 6: Anomaly monitoring

add_recommendation(
    area="Anomaly Monitoring",
    finding=(
        f"{anomaly_count:,} observations were included in the "
        f"combined anomaly output."
    ),
    recommendation=(
        "Create an exception-review process for unusual store-"
        "department-week sales observations. Check promotions, "
        "holiday effects, returns, data entry, and operational events "
        "before taking corrective action."
    ),
    priority="Medium",
    evidence=(
        "Phase 13 combined IQR and Isolation Forest anomaly results."
    ),
    limitation=(
        "Anomaly labels have no verified ground truth. An unusual "
        "observation is not necessarily an error or fraud. The "
        "combined output is the union of two detection methods."
    )
)


# Recommendation 7: Structural segmentation

add_recommendation(
    area="Store Segmentation",
    finding=(
        "Structural clustering identified groups associated with "
        "store type, size, and sales scale."
    ),
    recommendation=(
        "Use structural segments to organize store comparisons. "
        "Benchmark stores against others with similar structural "
        "characteristics rather than comparing every store directly."
    ),
    priority="Medium",
    evidence=(
        "Phase 14 K-Means analysis selected four structural clusters "
        "with a silhouette score of approximately 0.5193."
    ),
    limitation=(
        "The clusters strongly reflected existing store types. "
        "They should not be interpreted as independently discovered "
        "customer or market segments."
    )
)


# Recommendation 8: Behavioral segmentation

add_recommendation(
    area="Behavioral Segmentation",
    finding=(
        "Behavioral clustering identified differences in sales "
        "variability, holiday response, and historical sales trends."
    ),
    recommendation=(
        "Use behavioral profiles to identify stores that may need "
        "different monitoring and planning approaches. Investigate "
        "stable stores, holiday-responsive stores, and stores with "
        "declining historical trends separately."
    ),
    priority="Medium",
    evidence=(
        "Phase 15 identified two behavioral clusters. "
        "Phase 16 tested the grouping after removing sales per size."
    ),
    limitation=(
        "The behavioral clusters remain associated with store "
        "structure. The sensitivity model produced a small "
        "two-store cluster, which requires individual validation."
    )
)


# Recommendation 9: Markdown data quality

add_recommendation(
    area="Promotional Analytics",
    finding=(
        "Markdown variables contain substantial missingness, "
        "and some observed values are negative."
    ),
    recommendation=(
        "Improve promotion-data completeness and maintain clear "
        "definitions for markdown values. Track promotion dates, "
        "discount amounts, products, and campaign identifiers "
        "to support more reliable promotional evaluation."
    ),
    priority="Medium",
    evidence=(
        "Phase 1 data validation identified approximately "
        "50% to 64% missing values across markdown variables."
    ),
    limitation=(
        "The available data does not establish the causal effect "
        "of markdowns on sales. Missing markdown values must not "
        "automatically be interpreted as zero."
    )
)


# Recommendation 10: Economic indicators

add_recommendation(
    area="Economic Monitoring",
    finding=(
        "The dataset contains CPI and unemployment indicators."
    ),
    recommendation=(
        "Use economic indicators as contextual variables in "
        "exploratory reporting. Consider further analysis only "
        "after establishing appropriate geographic and temporal "
        "alignment."
    ),
    priority="Low",
    evidence=(
        "CPI and unemployment variables are present in the "
        "integrated dataset."
    ),
    limitation=(
        "These indicators do not independently establish the "
        "effect of economic conditions on store-level sales."
    )
)


# Recommendation 11: Returns and negative sales

add_recommendation(
    area="Sales Data Quality",
    finding=(
        f"{negative_sales_count:,} observations "
        f"({negative_sales_pct:.3f}%) have negative sales."
    ),
    recommendation=(
        "Review negative-sales observations separately to distinguish "
        "returns, corrections, and possible data-quality issues. "
        "Preserve valid negative transactions in reporting."
    ),
    priority="Medium",
    evidence=(
        "Negative sales observations were counted directly "
        "from Weekly_Sales."
    ),
    limitation=(
        "The dataset does not identify the reason for each "
        "negative observation."
    )
)


# ============================================================
# 18. SAVE RECOMMENDATIONS
# ============================================================

recommendations_df = pd.DataFrame(recommendations)

save_csv(
    recommendations_df,
    "business_recommendations.csv"
)


# ============================================================
# 19. CREATE CONSOLIDATED BUSINESS REPORT
# ============================================================

total_sales = safe_float(
    df["Weekly_Sales"].sum()
)

average_weekly_sales = safe_float(
    df["Weekly_Sales"].mean()
)

report = {
    "project": "Integrated Retail Analytics for Store Optimization",
    "phase": 17,
    "report_title": "Integrated Business Recommendations",
    "dataset_overview": {
        "observations": int(len(df)),
        "stores": int(df["Store"].nunique()),
        "departments": int(df["Dept"].nunique()),
        "date_start": str(df["Date"].min().date()),
        "date_end": str(df["Date"].max().date()),
        "total_observed_weekly_sales": total_sales,
        "average_sales_per_observation": average_weekly_sales
    },
    "sales_performance": {
        "top_10_stores": top_stores.to_dict(orient="records"),
        "bottom_10_stores": bottom_stores.to_dict(orient="records"),
        "top_15_departments": top_departments.to_dict(orient="records"),
        "bottom_15_departments": bottom_departments.to_dict(orient="records")
    },
    "holiday_analysis": {
        "holiday_average_sales": holiday_mean,
        "nonholiday_average_sales": nonholiday_mean,
        "holiday_uplift_pct": holiday_uplift_pct,
        "observations": holiday_performance.to_dict(orient="records")
    },
    "sales_data_quality": {
        "negative_sales_count": negative_sales_count,
        "negative_sales_pct": negative_sales_pct,
        "zero_sales_count": zero_sales_count,
        "zero_sales_pct": zero_sales_pct,
        "positive_sales_count": positive_sales_count
    },
    "anomaly_detection": anomaly_summary,
    "forecasting_metrics": forecast_metrics,
    "baseline_forecasting_metrics": baseline_metrics,
    "forecasting_comparison": forecast_comparison,
    "structural_segmentation": structural_summary,
    "behavioral_segmentation": behavioral_summary,
    "sensitivity_analysis": sensitivity_summary,
    "recommendations": recommendations,
    "methodological_limitations": [
        "Historical sales do not establish future business performance.",
        "Sales volume is not equivalent to profitability.",
        "The dataset does not contain inventory-on-hand or stockout records.",
        "The dataset does not contain gross margin or operating costs.",
        "Holiday comparisons are observational, not causal.",
        "Anomaly detection has no verified ground-truth labels.",
        "Store segmentation is descriptive and based on only 45 stores.",
        "Markdown missing values must not automatically be treated as zero.",
        "Forecasting uses rolling one-week-ahead evaluation.",
        "The test baseline was evaluated earlier in the project; "
        "the final model test results should be interpreted with "
        "the documented evaluation protocol."
    ]
}

with open(
    REPORT_DIR / "integrated_business_recommendations.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        default=str
    )


# ============================================================
# 20. GENERATE HUMAN-READABLE MARKDOWN REPORT
# ============================================================

lines = []

lines.append("# Integrated Retail Analytics for Store Optimization")
lines.append("")
lines.append("## Phase 17: Integrated Business Recommendations")
lines.append("")
lines.append("### 1. Executive Summary")
lines.append("")

lines.append(
    f"The integrated dataset contains **{len(df):,} observations**, "
    f"covering **{df['Store'].nunique()} stores** and "
    f"**{df['Dept'].nunique()} departments**."
)

lines.append(
    f"The observed period runs from **{df['Date'].min().date()}** "
    f"to **{df['Date'].max().date()}**."
)

lines.append(
    f"Total observed weekly sales across store-department records: "
    f"**{format_number(total_sales)}**."
)

lines.append("")
lines.append(
    "The project combines forecasting, anomaly detection, "
    "store segmentation, sales analysis, and data-quality "
    "assessment to support retail decision-making."
)
lines.append("")

lines.append("### 2. Store Performance")
lines.append("")

lines.append("| Store | Type | Total Sales | Average Weekly Sales |")
lines.append("|---:|:---:|---:|---:|")

for _, row in top_stores.iterrows():

    lines.append(
        f"| {row['Store']} | {row['Type']} | "
        f"{format_number(row['Total_Sales'])} | "
        f"{format_number(row['Average_Weekly_Sales'])} |"
    )

lines.append("")
lines.append(
    "**Business implication:** Compare stores with similar "
    "structural characteristics. Investigate differences in "
    "department mix, sales trends, and holiday response."
)
lines.append("")

lines.append("### 3. Department Performance")
lines.append("")

lines.append("| Department | Total Sales | Sales Share | Stores |")
lines.append("|---:|---:|---:|---:|")

for _, row in top_departments.iterrows():

    lines.append(
        f"| {row['Dept']} | "
        f"{format_number(row['Total_Sales'])} | "
        f"{format_number(row['Sales_Share_Pct'])}% | "
        f"{row['Store_Count']} |"
    )

lines.append("")
lines.append(
    "**Business implication:** Use department-level demand "
    "patterns to support replenishment planning. Do not use "
    "sales volume alone as a profitability measure."
)
lines.append("")

lines.append("### 4. Holiday Sales Analysis")
lines.append("")

lines.append(
    f"- Average holiday-observation sales: "
    f"{format_number(holiday_mean)}"
)

lines.append(
    f"- Average non-holiday-observation sales: "
    f"{format_number(nonholiday_mean)}"
)

lines.append(
    f"- Observed difference: "
    f"{format_number(holiday_uplift_pct)}%"
)

lines.append("")
lines.append(
    "**Recommendation:** Review store-level and department-level "
    "holiday response before allocating additional inventory, "
    "staffing, or promotional budgets."
)
lines.append("")

lines.append(
    "**Limitation:** This is an observational comparison and "
    "does not prove that holidays caused the difference."
)
lines.append("")

# ------------------------------------------------------------
# 5. FORECASTING PERFORMANCE
# ------------------------------------------------------------

lines.append("### 5. Forecasting")
lines.append("")

if forecast_metrics:

    lines.append("#### Tuned XGBoost — Test Performance")
    lines.append("")

    lines.append("| Metric | Result |")
    lines.append("|---|---:|")

    metric_labels = {
        "MAE": "Mean Absolute Error (MAE)",
        "RMSE": "Root Mean Squared Error (RMSE)",
        "R2": "R-squared",
        "WAPE": "Weighted Absolute Percentage Error (WAPE)",
        "Mean_Bias": "Mean Forecast Bias",
        "Observations": "Test Observations"
    }

    for key, value in forecast_metrics.items():

        label = metric_labels.get(key, key)

        if value is not None:
            lines.append(
                f"| {label} | {format_metric(key, value)} |"
            )

    lines.append("")
    lines.append("#### Naive Baseline — Test Performance")
    lines.append("")

    lines.append("| Metric | Result |")
    lines.append("|---|---:|")

    for key, value in baseline_metrics.items():

        label = metric_labels.get(key, key)

        if value is not None:
            lines.append(
                f"| {label} | {format_metric(key, value)} |"
            )

    lines.append("")

    improvement = forecast_comparison.get(
        "WAPE_Improvement_Percent"
    )

    if improvement is not None:

        lines.append(
            f"**WAPE improvement over the naive baseline: "
            f"{improvement:.2f}%**."
        )

    mae_improvement = forecast_comparison.get(
        "MAE_Improvement_Percent"
    )

    if mae_improvement is not None:

        lines.append(
            f"**MAE improvement over the naive baseline: "
            f"{mae_improvement:.2f}%**."
        )

    lines.append("")

    lines.append(
        "**Forecasting protocol:** One-week-ahead rolling "
        "forecasting. Actual sales from the preceding week are "
        "assumed to be available when generating the next week's "
        "forecast. This is not a fixed-origin multi-week forecast."
    )

    lines.append("")

    lines.append(
        "**Methodological disclosure:** The naive baseline was "
        "evaluated on the test partition during an earlier "
        "development phase. The test partition was not used to "
        "tune or select the XGBoost configurations. This is "
        "disclosed for methodological transparency."
    )

else:

    lines.append(
        "Forecast metrics could not be extracted. Verify the "
        "final model evaluation report."
    )

lines.append("")
lines.append(
    "**Recommendation:** Pilot one-week-ahead forecasts in "
    "weekly replenishment planning, incorporating actual inventory "
    "and supplier lead-time information before operational use."
)
lines.append("")

# ------------------------------------------------------------
# 6. ANOMALY DETECTION
# ------------------------------------------------------------

lines.append("### 6. Anomaly Detection")
lines.append("")

lines.append(
    f"- Combined anomaly observations: **{anomaly_count:,}**"
)

lines.append(
    f"- Percentage of integrated observations: "
    f"**{anomaly_pct:.2f}%**"
)

lines.append("")
lines.append(
    "**Recommendation:** Establish an exception-review process "
    "for unusual sales observations. Investigate promotions, "
    "returns, holidays, and data-quality issues before acting."
)
lines.append("")

lines.append(
    "**Limitation:** Anomaly detection does not prove an observation "
    "is erroneous or fraudulent."
)
lines.append("")

# ------------------------------------------------------------
# 7. STORE SEGMENTATION
# ------------------------------------------------------------

lines.append("### 7. Store Segmentation")
lines.append("")

lines.append(
    f"- Structural clusters: {len(structural_summary)}"
)

lines.append(
    f"- Behavioral clusters: {len(behavioral_summary)}"
)

lines.append(
    f"- Sensitivity analysis selected K: "
    f"{sensitivity_summary['Selected_K']}"
)

lines.append(
    f"- Sensitivity silhouette score: "
    f"{format_number(sensitivity_summary['Silhouette_Score'], 4)}"
)

lines.append(
    f"- Adjusted Rand Index: "
    f"{format_number(sensitivity_summary['Adjusted_Rand_Index'], 4)}"
)

lines.append("")
lines.append(
    "**Recommendation:** Use structural and behavioral profiles "
    "as complementary analytical views. Do not interpret either "
    "as proof of profitability or causal operational differences."
)
lines.append("")

# ------------------------------------------------------------
# 8. DATA QUALITY AND PROMOTIONAL ANALYSIS
# ------------------------------------------------------------

lines.append("### 8. Data Quality and Promotional Analysis")
lines.append("")

lines.append(
    f"- Negative sales observations: **{negative_sales_count:,}** "
    f"({negative_sales_pct:.3f}%)"
)

lines.append(
    f"- Zero sales observations: **{zero_sales_count:,}** "
    f"({zero_sales_pct:.3f}%)"
)

lines.append("")

lines.append(
    "Markdown missingness is calculated using unique Store-Date "
    "records from the integrated dataset, rather than expanded "
    "Store-Department-Date observations."
)

lines.append("")

for _, row in markdown_summary_df.iterrows():

    lines.append(
        f"- **{row['Markdown_Feature']}** missing: "
        f"{row['Missing_Pct']:.2f}% "
        f"({int(row['Missing_Count']):,} of "
        f"{int(row['Total_Store_Week_Records']):,} store-week records)"
    )

lines.append("")
lines.append(
    "**Recommendation:** Improve markdown data completeness "
    "and investigate negative sales rather than automatically "
    "discarding or replacing these observations."
)
lines.append("")

# ------------------------------------------------------------
# 9. CONSOLIDATED BUSINESS RECOMMENDATIONS
# ------------------------------------------------------------

lines.append("### 9. Consolidated Business Recommendations")
lines.append("")

for index, item in enumerate(recommendations, start=1):

    lines.append(
        f"#### {index}. {item['Business_Area']} "
        f"— {item['Priority']} Priority"
    )

    lines.append("")
    lines.append(f"**Finding:** {item['Finding']}")
    lines.append("")
    lines.append(
        f"**Recommended action:** {item['Recommended_Action']}"
    )
    lines.append("")
    lines.append(f"**Evidence:** {item['Evidence']}")
    lines.append("")
    lines.append(f"**Limitation:** {item['Limitation']}")
    lines.append("")

# ------------------------------------------------------------
# 10. LIMITATIONS
# ------------------------------------------------------------

lines.append("### 10. Limitations and Future Data Requirements")
lines.append("")

for limitation in report["methodological_limitations"]:

    lines.append(f"- {limitation}")

lines.append("")

# ------------------------------------------------------------
# 11. FUTURE DATA COLLECTION
# ------------------------------------------------------------

lines.append("### 11. Recommended Future Data Collection")
lines.append("")

lines.append(
    "To improve the commercial value of the analysis, "
    "the following additional data would be useful:"
)

lines.append("")
lines.append("- Inventory-on-hand and stockout records.")
lines.append("- Purchase orders and supplier lead times.")
lines.append("- Product-level transaction data.")
lines.append("- Selling prices and gross margins.")
lines.append("- Operating costs and staffing information.")
lines.append("- Promotion details and discount amounts.")
lines.append("- Product returns and transaction adjustments.")
lines.append(
    "- Customer-level data, subject to privacy requirements."
)
lines.append("")

# ------------------------------------------------------------
# 12. CONCLUSION
# ------------------------------------------------------------

lines.append("### 12. Conclusion")
lines.append("")

lines.append(
    "The project demonstrates how historical retail sales data "
    "can support demand forecasting, performance monitoring, "
    "anomaly identification, and store segmentation. The "
    "recommendations provide a starting point for operational "
    "validation rather than guaranteed business outcomes."
)

lines.append("")
lines.append("---")
lines.append(
    "Generated by Phase 17: Integrated Business Recommendations."
)

markdown_report = "\n".join(lines)

with open(
    REPORT_DIR / "integrated_business_recommendations.md",
    "w",
    encoding="utf-8"
) as file:

    file.write(markdown_report)

print(
    "\nMarkdown business report generated successfully:"
)
print(
    REPORT_DIR / "integrated_business_recommendations.md"
)


# ============================================================
# 21. FINAL EXECUTION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 17 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nDATASET SUMMARY")

print("Observations:", f"{len(df):,}")
print("Stores:", df["Store"].nunique())
print("Departments:", df["Dept"].nunique())

print("\nSALES SUMMARY")

print("Total observed sales:", format_number(total_sales))
print("Average sales per observation:", format_number(average_weekly_sales))

print("\nHOLIDAY ANALYSIS")

print("Holiday uplift:", format_number(holiday_uplift_pct), "%")

print("\nDATA QUALITY")

print("Negative sales:", f"{negative_sales_count:,}")
print("Zero sales:", f"{zero_sales_count:,}")

print("\nANOMALY DETECTION")

print("Combined anomalies:", f"{anomaly_count:,}")
print("Anomaly percentage:", f"{anomaly_pct:.2f}%")

print("\nSEGMENTATION")

print("Structural clusters:", len(structural_summary))
print("Behavioral clusters:", len(behavioral_summary))

print("\nRECOMMENDATIONS GENERATED:", len(recommendations))

print("\nREPORTS SAVED TO:")
print(REPORT_DIR)

print("\nSUPPORTING TABLES SAVED TO:")
print(TABLE_DIR)

print("\n" + "=" * 70)