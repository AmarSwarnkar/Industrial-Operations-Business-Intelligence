# ============================================================
# PROJECT: INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION
# PHASE 5: FORECASTING DATASET PREPARATION
# ============================================================

import json
import logging
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = (
    OUTPUT_DIR / "forecast_ready_dataset.parquet"
)

REPORT_FILE = (
    OUTPUT_DIR / "forecasting_preparation_report.json"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. DEFINE FORECASTING FEATURES
# ============================================================

TARGET = "Weekly_Sales"

FEATURES = [
    # Store and department information
    "Store",
    "Dept",
    "Type",
    "Size",

    # Calendar information known in advance
    "Year",
    "Month",
    "Quarter",
    "WeekOfYear",
    "DayOfWeek",
    "IsHoliday",

    # Historical sales
    "Lag_1",
    "Lag_2",
    "Lag_4",
    "Lag_13",

    # Historical rolling statistics
    "Rolling_Mean_4",
    "Rolling_Mean_13",
    "Rolling_Std_4"
]


# ============================================================
# 3. LOAD FEATURE-ENGINEERED DATA
# ============================================================

def load_data():

    logger.info("Loading feature-engineered dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    logger.info("Dataset loaded: %s", df.shape)

    return df


# ============================================================
# 4. PREPARE FORECASTING DATASET
# ============================================================

def prepare_forecasting_dataset(df):

    logger.info("Preparing one-week-ahead forecasting data...")

    required_columns = FEATURES + [TARGET, "Date"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Retain only forecasting-related columns.
    forecast_df = df[
        ["Date"] + FEATURES + [TARGET]
    ].copy()

    # A one-week-ahead forecast requires the previous
    # week's sales observation for that Store-Department.
    #
    # Rows without Lag_1 cannot satisfy this requirement.

    original_count = len(forecast_df)

    forecast_df = forecast_df.dropna(
        subset=["Lag_1"]
    ).copy()

    excluded_count = (
        original_count - len(forecast_df)
    )

    forecast_df = forecast_df.sort_values(
        ["Date", "Store", "Dept"]
    ).reset_index(drop=True)

    logger.info(
        "Rows excluded due to unavailable previous-week sales: %s",
        excluded_count
    )

    logger.info(
        "Forecasting dataset shape: %s",
        forecast_df.shape
    )

    return forecast_df, excluded_count


# ============================================================
# 5. CHRONOLOGICAL TRAIN-VALIDATION-TEST SPLIT
# ============================================================

def create_chronological_splits(df):

    logger.info("Creating chronological data partitions...")

    unique_dates = sorted(
        df["Date"].unique()
    )

    total_dates = len(unique_dates)

    train_end = int(total_dates * 0.70)

    validation_end = int(total_dates * 0.85)

    train_dates = unique_dates[:train_end]

    validation_dates = unique_dates[
        train_end:validation_end
    ]

    test_dates = unique_dates[
        validation_end:
    ]

    df["Dataset_Split"] = "Unassigned"

    df.loc[
        df["Date"].isin(train_dates),
        "Dataset_Split"
    ] = "Train"

    df.loc[
        df["Date"].isin(validation_dates),
        "Dataset_Split"
    ] = "Validation"

    df.loc[
        df["Date"].isin(test_dates),
        "Dataset_Split"
    ] = "Test"

    split_report = {}

    for split_name in [
        "Train",
        "Validation",
        "Test"
    ]:

        split_data = df[
            df["Dataset_Split"] == split_name
        ]

        split_report[split_name] = {

            "rows": int(len(split_data)),

            "unique_dates": int(
                split_data["Date"].nunique()
            ),

            "start_date": str(
                split_data["Date"].min().date()
            ),

            "end_date": str(
                split_data["Date"].max().date()
            )
        }

    # Validate chronological boundaries.

    if not (
        max(train_dates) <
        min(validation_dates) <
        max(validation_dates) <
        min(test_dates)
    ):

        raise ValueError(
            "Chronological split validation failed."
        )

    logger.info("Chronological splits created.")

    return df, split_report


# ============================================================
# 6. VALIDATE FORECASTING DATASET
# ============================================================

def validate_forecasting_dataset(df):

    logger.info("Validating forecasting dataset...")

    report = {

        "dataset_shape": [
            int(df.shape[0]),
            int(df.shape[1])
        ],

        "target_variable": TARGET,

        "predictor_features": FEATURES,

        "predictor_count": len(FEATURES),

        "missing_target_values": int(
            df[TARGET].isna().sum()
        ),

        "missing_predictor_values": {

            col: int(df[col].isna().sum())

            for col in FEATURES
        },

        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "duplicate_business_keys": int(
            df.duplicated(
                subset=["Store", "Dept", "Date"]
            ).sum()
        ),

        "date_range": {

            "start": str(
                df["Date"].min().date()
            ),

            "end": str(
                df["Date"].max().date()
            )
        },

        "unique_stores": int(
            df["Store"].nunique()
        ),

        "unique_departments": int(
            df["Dept"].nunique()
        )
    }

    if report["missing_target_values"] > 0:

        raise ValueError(
            "Missing target values detected."
        )

    if report["duplicate_business_keys"] > 0:

        raise ValueError(
            "Duplicate Store-Dept-Date records detected."
        )

    if not df["Dataset_Split"].isin(
        ["Train", "Validation", "Test"]
    ).all():

        raise ValueError(
            "Invalid dataset split labels detected."
        )

    logger.info("Forecasting dataset validation completed.")

    return report


# ============================================================
# 7. SAVE OUTPUTS
# ============================================================

def save_outputs(df, report):

    logger.info("Saving forecasting dataset...")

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
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("INTEGRATED RETAIL ANALYTICS")

    print("PHASE 5: FORECASTING DATASET PREPARATION")

    print("=" * 65)

    df = load_data()

    forecast_df, excluded_count = (
        prepare_forecasting_dataset(df)
    )

    forecast_df, split_report = (
        create_chronological_splits(
            forecast_df
        )
    )

    validation_report = (
        validate_forecasting_dataset(
            forecast_df
        )
    )

    complete_report = {

        "project": (
            "Integrated Retail Analytics "
            "for Store Optimization"
        ),

        "forecasting_strategy": (
            "One-week-ahead sales forecasting"
        ),

        "target": TARGET,

        "excluded_rows_without_lag_1": (
            excluded_count
        ),

        "chronological_split": split_report,

        "validation": validation_report
    }

    save_outputs(
        forecast_df,
        complete_report
    )

    print("\n" + "=" * 65)

    print("FORECASTING DATA PREPARATION COMPLETED")

    print("=" * 65)

    print(
        f"Final dataset shape: {forecast_df.shape}"
    )

    print(
        f"Excluded rows: {excluded_count}"
    )

    print("\nCHRONOLOGICAL DATA SPLITS")

    for split_name, details in split_report.items():

        print(f"\n{split_name}")

        print(f"Rows: {details['rows']}")

        print(
            f"Dates: {details['start_date']} "
            f"to {details['end_date']}"
        )

        print(
            f"Unique dates: {details['unique_dates']}"
        )

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)

    print(REPORT_FILE)

    print("\n" + "=" * 65)


if __name__ == "__main__":

    main()