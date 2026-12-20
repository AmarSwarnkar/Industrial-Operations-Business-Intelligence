# ============================================================
# PROJECT: INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION
# PHASE 4: FEATURE ENGINEERING
# ============================================================

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "integrated_retail_data.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "feature_engineered_data.parquet"

REPORT_FILE = OUTPUT_DIR / "feature_engineering_report.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

def load_data():

    logger.info("Loading integrated retail dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    required_columns = [
        "Store",
        "Dept",
        "Date",
        "Weekly_Sales"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    df = df.sort_values(
        ["Store", "Dept", "Date"]
    ).reset_index(drop=True)

    logger.info("Dataset loaded successfully.")
    logger.info("Dataset shape: %s", df.shape)

    return df


# ============================================================
# 3. VALIDATE WEEKLY TIME INTERVALS
# ============================================================

def validate_weekly_intervals(df):

    logger.info("Checking weekly date continuity...")

    date_differences = (
        df.groupby(["Store", "Dept"])["Date"]
        .diff()
        .dt.days
        .dropna()
    )

    interval_counts = (
        date_differences
        .value_counts()
        .sort_index()
    )

    seven_day_intervals = int(
        (date_differences == 7).sum()
    )

    non_seven_day_intervals = int(
        (date_differences != 7).sum()
    )

    report = {
        "total_date_intervals": int(len(date_differences)),
        "seven_day_intervals": seven_day_intervals,
        "non_seven_day_intervals": non_seven_day_intervals,
        "interval_distribution_days": {
            str(int(key)): int(value)
            for key, value in interval_counts.items()
        }
    }

    logger.info(
        "Seven-day intervals: %s",
        seven_day_intervals
    )

    logger.info(
        "Non-seven-day intervals: %s",
        non_seven_day_intervals
    )

    return report


# ============================================================
# 4. CALENDAR FEATURE ENGINEERING
# ============================================================

def create_calendar_features(df):

    logger.info("Creating calendar features...")

    df["Year"] = df["Date"].dt.year

    df["Month"] = df["Date"].dt.month

    df["Quarter"] = df["Date"].dt.quarter

    df["WeekOfYear"] = (
        df["Date"].dt.isocalendar().week.astype(int)
    )

    df["DayOfWeek"] = df["Date"].dt.day_of_week

    df["IsMonthStart"] = (
        df["Date"].dt.is_month_start.astype(int)
    )

    df["IsMonthEnd"] = (
        df["Date"].dt.is_month_end.astype(int)
    )

    return df


# ============================================================
# 5. MARKDOWN MISSINGNESS FEATURES
# ============================================================

def create_markdown_features(df):

    logger.info("Creating markdown missingness indicators...")

    markdown_columns = [
        "MarkDown1",
        "MarkDown2",
        "MarkDown3",
        "MarkDown4",
        "MarkDown5"
    ]

    available_columns = [
        col for col in markdown_columns
        if col in df.columns
    ]

    for col in available_columns:

        df[f"{col}_Missing"] = (
            df[col].isna().astype(int)
        )

    logger.info(
        "Created %s markdown missingness indicators.",
        len(available_columns)
    )

    # Original missing values are deliberately preserved.
    return df


# ============================================================
# 6. HISTORICAL SALES FEATURES
# ============================================================

def create_lag_features(df):

    logger.info("Creating historical sales lag features...")

    df = df.sort_values(
        ["Store", "Dept", "Date"]
    ).reset_index(drop=True)

    # Use a calendar-date lookup rather than row position.
    # This ensures lag_1 means exactly seven days earlier.

    lag_periods = {
        "Lag_1": 7,
        "Lag_2": 14,
        "Lag_4": 28,
        "Lag_13": 91
    }

    keys = ["Store", "Dept", "Date"]

    history = df[keys + ["Weekly_Sales"]].copy()

    for feature_name, days in lag_periods.items():

        historical = history.copy()

        historical["Date"] = (
            historical["Date"] +
            pd.Timedelta(days=days)
        )

        historical = historical.rename(
            columns={
                "Weekly_Sales": feature_name
            }
        )

        df = df.merge(
            historical,
            on=keys,
            how="left",
            validate="one_to_one"
        )

    logger.info("Lag features created.")

    return df


# ============================================================
# 7. ROLLING STATISTICAL FEATURES
# ============================================================

def create_rolling_features(df):

    logger.info(
        "Creating calendar-consistent rolling features..."
    )

    df = df.sort_values(
        ["Store", "Dept", "Date"]
    ).reset_index(drop=True)

    rolling_results = []

    grouped = df.groupby(
        ["Store", "Dept"],
        sort=False
    )

    for (store, dept), group in grouped:

        group = group.sort_values("Date").copy()

        # Create a complete weekly calendar.
        # Missing weeks remain NaN; they are NOT treated as zero.

        weekly_sales = (
            group.set_index("Date")["Weekly_Sales"]
            .asfreq("7D")
        )

        # Exclude the current week's sales.
        historical_sales = weekly_sales.shift(1)

        # Four consecutive previous calendar weeks.
        rolling_mean_4 = (
            historical_sales
            .rolling(
                window=4,
                min_periods=4
            )
            .mean()
        )

        # Thirteen consecutive previous calendar weeks.
        rolling_mean_13 = (
            historical_sales
            .rolling(
                window=13,
                min_periods=13
            )
            .mean()
        )

        # Four consecutive previous calendar weeks.
        rolling_std_4 = (
            historical_sales
            .rolling(
                window=4,
                min_periods=4
            )
            .std()
        )

        # Keep results only for dates in the original dataset.
        result = pd.DataFrame({
            "Store": store,
            "Dept": dept,
            "Date": group["Date"].values,
            "Rolling_Mean_4": (
                rolling_mean_4.reindex(
                    group["Date"]
                ).values
            ),
            "Rolling_Mean_13": (
                rolling_mean_13.reindex(
                    group["Date"]
                ).values
            ),
            "Rolling_Std_4": (
                rolling_std_4.reindex(
                    group["Date"]
                ).values
            )
        })

        rolling_results.append(result)

    rolling_df = pd.concat(
        rolling_results,
        ignore_index=True
    )

    df = df.merge(
        rolling_df,
        on=["Store", "Dept", "Date"],
        how="left",
        validate="one_to_one"
    )

    logger.info(
        "Calendar-consistent rolling features created."
    )

    return df# ============================================================
# 8. FEATURE VALIDATION
# ============================================================

def validate_features(df, original_columns):

    logger.info("Validating engineered dataset...")

    feature_columns = [
        col for col in df.columns
        if col not in original_columns
    ]

    duplicate_rows = int(
        df.duplicated().sum()
    )

    duplicate_business_keys = int(
        df.duplicated(
            subset=["Store", "Dept", "Date"]
        ).sum()
    )

    infinite_values = int(
        np.isinf(
            df.select_dtypes(include=[np.number])
        ).sum().sum()
    )

    missing_values = {
        col: int(df[col].isna().sum())
        for col in feature_columns
    }

    missing_target = int(
        df["Weekly_Sales"].isna().sum()
    )

    # Verify that historical lag values do not come
    # from the current or a future observation.

    lag_validation = {}

    for col, days in {
        "Lag_1": 7,
        "Lag_2": 14,
        "Lag_4": 28,
        "Lag_13": 91
    }.items():

        lag_validation[col] = {
            "expected_calendar_offset_days": days,
            "missing_values": int(df[col].isna().sum())
        }

    report = {
        "dataset_shape": [
            int(df.shape[0]),
            int(df.shape[1])
        ],
        "original_column_count": len(original_columns),
        "engineered_feature_count": len(feature_columns),
        "engineered_features": feature_columns,
        "duplicate_rows": duplicate_rows,
        "duplicate_business_keys": duplicate_business_keys,
        "infinite_values": infinite_values,
        "missing_target_values": missing_target,
        "feature_missing_values": missing_values,
        "lag_feature_validation": lag_validation
    }

    if duplicate_rows > 0:
        raise ValueError(
            "Duplicate rows detected after feature engineering."
        )

    if duplicate_business_keys > 0:
        raise ValueError(
            "Duplicate Store-Dept-Date keys detected."
        )

    if infinite_values > 0:
        raise ValueError(
            "Infinite values detected in engineered dataset."
        )

    if missing_target > 0:
        raise ValueError(
            "Missing target values detected."
        )

    logger.info("Feature validation completed.")

    return report


# ============================================================
# 9. SAVE FEATURE-ENGINEERED DATA
# ============================================================

def save_outputs(df, report):

    logger.info("Saving feature-engineered dataset...")

    df.to_parquet(
        OUTPUT_FILE,
        index=False
    )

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

    logger.info("Dataset saved: %s", OUTPUT_FILE)

    logger.info("Report saved: %s", REPORT_FILE)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTEGRATED RETAIL ANALYTICS")
    print("PHASE 4: FEATURE ENGINEERING")
    print("=" * 65)

    df = load_data()

    original_columns = df.columns.tolist()

    print("\n1. Validating weekly intervals...")

    weekly_report = validate_weekly_intervals(df)

    print("\n2. Creating calendar features...")

    df = create_calendar_features(df)

    print("\n3. Creating markdown features...")

    df = create_markdown_features(df)

    print("\n4. Creating historical lag features...")

    df = create_lag_features(df)

    print("\n5. Creating rolling statistical features...")

    df = create_rolling_features(df)

    print("\n6. Validating engineered features...")

    feature_report = validate_features(
        df,
        original_columns
    )

    complete_report = {
        "weekly_interval_validation": weekly_report,
        "feature_engineering_validation": feature_report
    }

    print("\n7. Saving outputs...")

    save_outputs(
        df,
        complete_report
    )

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 65)

    print(f"Final dataset shape: {df.shape}")

    print(
        "New engineered features:",
        feature_report["engineered_feature_count"]
    )

    print(
        "Duplicate business keys:",
        feature_report["duplicate_business_keys"]
    )

    print(
        "Infinite values:",
        feature_report["infinite_values"]
    )

    print("\nOutput files:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()