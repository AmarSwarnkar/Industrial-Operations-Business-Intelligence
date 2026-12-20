from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"


def inspect_json(title, file_path):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    if not file_path.exists():
        print("FILE NOT FOUND:", file_path)
        return

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key, value in data.items():

            if isinstance(value, dict):
                print(f"\n{key}:")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, (dict, list)):
                        print(
                            f"  {sub_key}: "
                            f"{type(sub_value).__name__}, "
                            f"length={len(sub_value)}"
                        )
                    else:
                        print(f"  {sub_key}: {sub_value}")

            elif isinstance(value, list):
                print(f"\n{key}: List, length={len(value)}")
                if value:
                    print("  First item:", value[0])

            else:
                print(f"{key}: {value}")

    else:
        print("JSON root type:", type(data).__name__)


def inspect_parquet(title, file_path):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    if not file_path.exists():
        print("FILE NOT FOUND:", file_path)
        return

    df = pd.read_parquet(file_path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))


# Forecasting
inspect_json(
    "FORECASTING EVALUATION REPORT",
    OUTPUT / "forecasting" / "final_model_evaluation_report.json"
)

# Business recommendations
inspect_json(
    "INTEGRATED BUSINESS RECOMMENDATIONS",
    OUTPUT / "business_recommendations" /
    "reports" / "integrated_business_recommendations.json"
)

inspect_parquet(
    "ANOMALY DETECTION RESULTS",
    OUTPUT / "anomaly_detection" / "retail_anomaly_results.parquet"
)

# Structural segmentation
inspect_json(
    "STRUCTURAL STORE SEGMENTATION",
    OUTPUT / "store_segmentation" /
    "reports" / "store_segmentation_report.json"
)

# Behavioral segmentation
inspect_json(
    "BEHAVIORAL STORE SEGMENTATION",
    OUTPUT / "behavioral_store_segmentation" /
    "reports" / "behavioral_store_segmentation_report.json"
)

# Behavioral sensitivity
inspect_json(
    "BEHAVIORAL SEGMENTATION SENSITIVITY",
    OUTPUT / "behavioral_segmentation_sensitivity" /
    "reports" / "behavioral_sensitivity_report.json"
)

# Business recommendation table
inspect_parquet(
    "SKIPPING CSV CHECK: BUSINESS RECOMMENDATIONS TABLE",
    OUTPUT / "business_recommendations" /
    "tables" / "business_recommendations.csv"
) if False else None

csv_path = (
    OUTPUT / "business_recommendations" /
    "tables" / "business_recommendations.csv"
)

print("\n" + "=" * 75)
print("BUSINESS RECOMMENDATIONS CSV")
print("=" * 75)

if csv_path.exists():
    recommendations = pd.read_csv(csv_path)
    print("Shape:", recommendations.shape)
    print("Columns:", recommendations.columns.tolist())
    print(recommendations.head(5).to_string(index=False))
else:
    print("FILE NOT FOUND:", csv_path)


print("\n" + "=" * 75)
print("SCHEMA INSPECTION COMPLETED")
print("=" * 75)