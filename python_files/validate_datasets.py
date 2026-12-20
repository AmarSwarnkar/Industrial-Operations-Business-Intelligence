import os
import pandas as pd

# Project root directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_PATH = os.path.join(BASE_DIR, "Dataset")

# Load datasets
features = pd.read_csv(
    os.path.join(DATASET_PATH, "Features data set.csv")
)

sales = pd.read_csv(
    os.path.join(DATASET_PATH, "sales data-set.csv")
)

stores = pd.read_csv(
    os.path.join(DATASET_PATH, "stores data-set.csv")
)

# Convert dates using day-first format
for df in [features, sales]:
    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

print("=" * 80)
print("DATASET RELATIONSHIP VALIDATION")
print("=" * 80)

# 1. Date ranges
for name, df in [
    ("Features", features),
    ("Sales", sales)
]:
    print(f"\n{name} Date Range:")
    print("Start:", df["Date"].min())
    print("End:", df["Date"].max())
    print("Unique Dates:", df["Date"].nunique())

# 2. Store coverage
print("\nStore Coverage:")
print("Features:", features["Store"].nunique())
print("Sales:", sales["Store"].nunique())
print("Stores:", stores["Store"].nunique())

# 3. Department coverage
print("\nUnique Departments:", sales["Dept"].nunique())

# 4. Validate feature key uniqueness
print("\nFeatures Duplicate Store-Date Keys:",
      features.duplicated(["Store", "Date"]).sum())

# 5. Validate sales key uniqueness
print("Sales Duplicate Store-Dept-Date Keys:",
      sales.duplicated(["Store", "Dept", "Date"]).sum())

# 6. Validate store key uniqueness
print("Duplicate Store IDs:",
      stores["Store"].duplicated().sum())

# 7. Sales anomalies
print("\nSales Distribution:")
print("Negative Sales:", (sales["Weekly_Sales"] < 0).sum())
print("Zero Sales:", (sales["Weekly_Sales"] == 0).sum())
print("Positive Sales:", (sales["Weekly_Sales"] > 0).sum())

# 8. Date overlap
feature_dates = set(features["Date"].dropna())
sales_dates = set(sales["Date"].dropna())

common_dates = feature_dates.intersection(sales_dates)

print("\nDate Overlap:")
print("Common Dates:", len(common_dates))
print("Features Only:", len(feature_dates - sales_dates))
print("Sales Only:", len(sales_dates - feature_dates))

# 9. Merge validation
merged = sales.merge(
    features,
    on=["Store", "Date"],
    how="left",
    validate="many_to_one",
    indicator=True
)

print("\nSales-Features Merge:")
print(merged["_merge"].value_counts())

# 10. Add store information
merged = merged.merge(
    stores,
    on="Store",
    how="left",
    validate="many_to_one",
    indicator="store_merge"
)

print("\nStore Merge:")
print(merged["store_merge"].value_counts())

print("\nFinal Integrated Dataset Shape:")
print(merged.shape)

print("\n" + "=" * 80)
print("VALIDATION COMPLETED")
print("=" * 80)