import os
import pandas as pd

# Get project root directory (parent of python_files)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset directory
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")

datasets = {
    "Features": "Features data set.csv",
    "Sales": "sales data-set.csv",
    "Stores": "stores data-set.csv"
}

for name, filename in datasets.items():

    filepath = os.path.join(DATASET_PATH, filename)

    print("\n" + "=" * 80)
    print(f"DATASET: {name}")
    print("=" * 80)

    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        continue

    df = pd.read_csv(filepath)

    print(f"\nShape: {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nFirst Five Records:")
    print(df.head().to_string())

    print("\nStatistical Summary:")
    print(df.describe(include="all").to_string())

print("\n" + "=" * 80)
print("DATASET INSPECTION COMPLETED")
print("=" * 80)