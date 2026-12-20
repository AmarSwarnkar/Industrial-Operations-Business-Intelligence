from pathlib import Path
import json

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKS = {
    "Integrated Dataset":
        ROOT / "data/processed/integrated_retail_data.parquet",

    "Feature Engineered Dataset":
        ROOT / "data/processed/feature_engineered_data.parquet",

    "Forecast Ready Dataset":
        ROOT / "data/processed/forecast_ready_dataset.parquet",

    "Forecast Evaluation Report":
        ROOT / "outputs/forecasting/final_model_evaluation_report.json",

    "Test Predictions":
        ROOT / "outputs/forecasting/predictions/xgboost_tuned_test_predictions.parquet",

    "Anomaly Results":
        ROOT / "outputs/anomaly_detection/retail_anomaly_results.parquet",

    "Business Recommendations":
        ROOT / "outputs/business_recommendations/reports/integrated_business_recommendations.json",

    "Business Recommendations CSV":
        ROOT / "outputs/business_recommendations/tables/business_recommendations.csv",
}


# ============================================================
# 2. CHECK FILE EXISTENCE
# ============================================================

print("\n" + "=" * 65)
print("DASHBOARD ASSET VERIFICATION")
print("=" * 65)

for name, path in CHECKS.items():

    status = "FOUND" if path.exists() else "MISSING"

    print(f"{name:<32} : {status}")

    if path.exists():
        print(f"  Path: {path}")


# ============================================================
# 3. INSPECT SEGMENTATION REPORT FILENAMES
# ============================================================

segmentation_folders = [
    ROOT / "outputs/store_segmentation/reports",
    ROOT / "outputs/behavioral_store_segmentation/reports",
    ROOT / "outputs/behavioral_segmentation_sensitivity/reports",
]

print("\n" + "=" * 65)
print("SEGMENTATION REPORT FILES")
print("=" * 65)

for folder in segmentation_folders:

    print(f"\nFolder: {folder}")

    if folder.exists():

        json_files = list(folder.glob("*.json"))

        if json_files:
            for file in json_files:
                print(f"  FOUND: {file.name}")
        else:
            print("  No JSON reports found.")

    else:
        print("  Folder does not exist.")


# ============================================================
# 4. INSPECT FORECASTING REPORT STRUCTURE
# ============================================================

forecast_path = CHECKS["Forecast Evaluation Report"]

if forecast_path.exists():

    print("\n" + "=" * 65)
    print("FORECASTING REPORT STRUCTURE")
    print("=" * 65)

    with open(forecast_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    print("Top-level JSON keys:")

    if isinstance(report, dict):

        for key, value in report.items():

            if isinstance(value, dict):
                print(f"  {key}: {list(value.keys())}")

            elif isinstance(value, list):
                print(f"  {key}: List with {len(value)} items")

            else:
                print(f"  {key}: {value}")


# ============================================================
# 5. INSPECT TEST PREDICTIONS
# ============================================================

prediction_path = CHECKS["Test Predictions"]

if prediction_path.exists():

    print("\n" + "=" * 65)
    print("TEST PREDICTIONS STRUCTURE")
    print("=" * 65)

    predictions = pd.read_parquet(prediction_path)

    print("Shape:", predictions.shape)

    print("\nColumns:")
    print(predictions.columns.tolist())

    print("\nFirst five rows:")
    print(predictions.head().to_string(index=False))


# ============================================================
# 6. FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("VERIFICATION COMPLETED")
print("=" * 65)