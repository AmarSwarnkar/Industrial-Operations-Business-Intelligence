"""
PROJECT: Integrated Retail Analytics for Store Optimization

MODULE: Data Processing and Integration

PURPOSE:
1. Load three retail datasets.
2. Inspect their structures.
3. Validate data quality.
4. Check duplicate records and missing values.
5. Validate primary and foreign keys.
6. Integrate all datasets.
7. Generate a data-quality report.
8. Save the integrated dataset for further analysis.

Author: Amar Swarnkar
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import json

from pathlib import Path
from datetime import datetime


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "Dataset"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SALES_FILE = DATASET_DIR / "sales data-set.csv"
FEATURES_FILE = DATASET_DIR / "Features data set.csv"
STORES_FILE = DATASET_DIR / "stores data-set.csv"


# ============================================================
# 3. DATA LOADING
# ============================================================

def load_datasets():

    print("\n" + "=" * 65)
    print("STEP 1: LOADING DATASETS")
    print("=" * 65)

    required_files = [
        SALES_FILE,
        FEATURES_FILE,
        STORES_FILE
    ]

    for file in required_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {file}"
            )

    sales = pd.read_csv(SALES_FILE)

    features = pd.read_csv(FEATURES_FILE)

    stores = pd.read_csv(STORES_FILE)

    print("\nDatasets loaded successfully!")

    print(f"\nSales Dataset: {sales.shape}")
    print(f"Features Dataset: {features.shape}")
    print(f"Stores Dataset: {stores.shape}")

    return sales, features, stores


# ============================================================
# 4. STANDARDIZE COLUMN NAMES
# ============================================================

def standardize_columns(sales, features, stores):

    print("\nSTEP 2: STANDARDIZING COLUMN NAMES")

    sales.columns = sales.columns.str.strip()

    features.columns = features.columns.str.strip()

    stores.columns = stores.columns.str.strip()

    expected_columns = {
        "sales": {
            "Store", "Dept", "Date",
            "Weekly_Sales", "IsHoliday"
        },
        "features": {
            "Store", "Date", "Temperature",
            "Fuel_Price", "MarkDown1", "MarkDown2",
            "MarkDown3", "MarkDown4", "MarkDown5",
            "CPI", "Unemployment", "IsHoliday"
        },
        "stores": {
            "Store", "Type", "Size"
        }
    }

    datasets = {
        "sales": sales,
        "features": features,
        "stores": stores
    }

    for name, required in expected_columns.items():

        missing = required - set(datasets[name].columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

    print("Column validation successful.")

    return sales, features, stores


# ============================================================
# 5. DATA TYPE VALIDATION
# ============================================================

def validate_data_types(sales, features, stores):

    print("\nSTEP 3: VALIDATING DATA TYPES")

    # Parse dates using the validated day-first convention.
    for df, name in [
        (sales, "sales"),
        (features, "features")
    ]:

        df["Date"] = pd.to_datetime(
            df["Date"],
            dayfirst=True,
            errors="coerce"
        )

        if df["Date"].isna().any():

            raise ValueError(
                f"Invalid or unparseable dates found in {name}."
            )

    # Numeric fields
    sales["Store"] = pd.to_numeric(
        sales["Store"], errors="raise"
    ).astype("int64")

    sales["Dept"] = pd.to_numeric(
        sales["Dept"], errors="raise"
    ).astype("int64")

    sales["Weekly_Sales"] = pd.to_numeric(
        sales["Weekly_Sales"], errors="raise"
    )

    features["Store"] = pd.to_numeric(
        features["Store"], errors="raise"
    ).astype("int64")

    stores["Store"] = pd.to_numeric(
        stores["Store"], errors="raise"
    ).astype("int64")

    stores["Size"] = pd.to_numeric(
        stores["Size"], errors="raise"
    )

    # Validate binary holiday indicators
    for df, name in [
        (sales, "sales"),
        (features, "features")
    ]:

        df["IsHoliday"] = df["IsHoliday"].astype(str).str.strip()

        invalid = ~df["IsHoliday"].isin(["True", "False"])

        if invalid.any():
            raise ValueError(
                f"Unexpected IsHoliday values in {name}."
            )

        df["IsHoliday"] = df["IsHoliday"].map({
            "True": True,
            "False": False
        })

    print("Data type validation successful.")

    return sales, features, stores


# ============================================================
# 6. DATA QUALITY ANALYSIS
# ============================================================

def generate_quality_report(sales, features, stores):

    print("\nSTEP 4: DATA QUALITY ANALYSIS")

    report = {}

    datasets = {
        "sales": sales,
        "features": features,
        "stores": stores
    }

    for name, df in datasets.items():

        report[name] = {

            "rows": int(df.shape[0]),

            "columns": int(df.shape[1]),

            "missing_values": {
                col: int(count)
                for col, count in
                df.isnull().sum().items()
                if count > 0
            },

            "duplicate_rows": int(
                df.duplicated().sum()
            ),

            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            }
        }

        print(f"\n{name.upper()} DATASET")

        print("Shape:", df.shape)

        print("Duplicate rows:", df.duplicated().sum())

        print("Missing values:")

        print(df.isnull().sum()[df.isnull().sum() > 0])

    return report


# ============================================================
# 7. BUSINESS KEY VALIDATION
# ============================================================

def validate_business_keys(sales, features, stores):

    print("\nSTEP 5: BUSINESS KEY VALIDATION")

    # Sales must have unique Store-Department-Date combinations.
    if sales.duplicated(
        subset=["Store", "Dept", "Date"]
    ).any():

        raise ValueError(
            "Duplicate Store-Dept-Date keys found in sales."
        )

    # Features must have unique Store-Date combinations.
    if features.duplicated(
        subset=["Store", "Date"]
    ).any():

        raise ValueError(
            "Duplicate Store-Date keys found in features."
        )

    # Store identifier must be unique.
    if stores["Store"].duplicated().any():

        raise ValueError(
            "Duplicate Store identifiers found."
        )

    print("Sales business keys: VALID")

    print("Features business keys: VALID")

    print("Store identifiers: VALID")


# ============================================================
# 8. INVESTIGATE SALES VALUES
# ============================================================

def investigate_sales(sales):

    print("\nSTEP 6: SALES DISTRIBUTION INVESTIGATION")

    negative = int(
        (sales["Weekly_Sales"] < 0).sum()
    )

    zero = int(
        (sales["Weekly_Sales"] == 0).sum()
    )

    positive = int(
        (sales["Weekly_Sales"] > 0).sum()
    )

    print("Negative sales:", negative)

    print("Zero sales:", zero)

    print("Positive sales:", positive)

    print("\nWeekly Sales Statistics:")

    print(
        sales["Weekly_Sales"].describe()
    )

    print(
        "\nNote: Negative sales are retained for investigation."
    )


# ============================================================
# 9. DATASET INTEGRATION
# ============================================================

def integrate_datasets(sales, features, stores):

    print("\nSTEP 7: INTEGRATING DATASETS")

    # Merge sales and features.
    integrated = sales.merge(
        features,
        on=["Store", "Date"],
        how="left",
        suffixes=("", "_Feature"),
        validate="many_to_one",
        indicator="_features_merge"
    )

    feature_merge_counts = (
        integrated["_features_merge"]
        .value_counts()
        .to_dict()
    )

    print("\nSales + Features merge:")

    print(feature_merge_counts)

    if not integrated["_features_merge"].eq("both").all():

        raise ValueError(
            "Some sales records have no matching features."
        )

    integrated.drop(
        columns="_features_merge",
        inplace=True
    )

    # The sales dataset's holiday field is retained as IsHoliday.
    # The features dataset's holiday field is retained separately.
    # This allows us to identify disagreements rather than
    # silently discarding either source.

    integrated.rename(
        columns={
            "IsHoliday_Feature": "IsHoliday_Feature"
        },
        inplace=True
    )

    # Merge store metadata.
    integrated = integrated.merge(
        stores,
        on="Store",
        how="left",
        validate="many_to_one",
        indicator="_store_merge"
    )

    store_merge_counts = (
        integrated["_store_merge"]
        .value_counts()
        .to_dict()
    )

    print("\nStore metadata merge:")

    print(store_merge_counts)

    if not integrated["_store_merge"].eq("both").all():

        raise ValueError(
            "Some sales records have no matching store metadata."
        )

    integrated.drop(
        columns="_store_merge",
        inplace=True
    )

    # Check holiday indicator disagreements.
    holiday_disagreements = int(
        (
            integrated["IsHoliday"]
            != integrated["IsHoliday_Feature"]
        ).sum()
    )

    print(
        "\nHoliday indicator disagreements:",
        holiday_disagreements
    )

    print("\nFinal integrated dataset:", integrated.shape)

    return integrated, holiday_disagreements


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

def save_outputs(integrated, report, holiday_disagreements):

    print("\nSTEP 8: SAVING PROCESSED DATA")

    # Parquet provides efficient storage and preserves data types.
    parquet_path = (
        PROCESSED_DIR / "integrated_retail_data.parquet"
    )

    integrated.to_parquet(
        parquet_path,
        index=False
    )

    # Save quality report.
    report["integration"] = {

        "integrated_rows": int(integrated.shape[0]),

        "integrated_columns": int(integrated.shape[1]),

        "holiday_indicator_disagreements": holiday_disagreements,

        "date_min": str(integrated["Date"].min().date()),

        "date_max": str(integrated["Date"].max().date()),

        "unique_stores": int(integrated["Store"].nunique()),

        "unique_departments": int(integrated["Dept"].nunique())
    }

    report_path = (
        PROCESSED_DIR / "data_quality_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nSaved files:")

    print(parquet_path)

    print(report_path)


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("INTEGRATED RETAIL ANALYTICS")

    print("DATA PROCESSING PIPELINE")

    print("=" * 65)

    sales, features, stores = load_datasets()

    sales, features, stores = standardize_columns(
        sales, features, stores
    )

    sales, features, stores = validate_data_types(
        sales, features, stores
    )

    report = generate_quality_report(
        sales, features, stores
    )

    validate_business_keys(
        sales, features, stores
    )

    investigate_sales(sales)

    integrated, disagreements = integrate_datasets(
        sales, features, stores
    )

    save_outputs(
        integrated,
        report,
        disagreements
    )

    print("\n" + "=" * 65)

    print("DATA PROCESSING COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nPIPELINE EXECUTION FAILED")

        print("Error:", error)

        raise