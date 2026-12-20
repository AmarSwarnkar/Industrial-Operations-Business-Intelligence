"""
PHASE 14: STORE SEGMENTATION
Project: Integrated Retail Analytics for Store Optimization

Objective:
Segment retail stores using store-level sales performance,
sales variability, store size, sales efficiency, holiday response,
and store type.

Algorithm:
- K-Means clustering
- StandardScaler
- Silhouette Score for selecting candidate cluster count
- PCA for two-dimensional visualization

Outputs:
- Store-level cluster assignments
- Cluster profiles
- Silhouette score report
- PCA visualization
- Cluster comparison charts
- Saved clustering model and scaler

Important:
This is exploratory segmentation. Cluster labels do not represent
predefined business categories or causal relationships.
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "integrated_retail_data.parquet"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "store_segmentation"
CHART_DIR = OUTPUT_ROOT / "charts"
REPORT_DIR = OUTPUT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

for directory in [CHART_DIR, REPORT_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

MIN_CLUSTERS = 2
MAX_CLUSTERS = 6

print("=" * 75)
print("PHASE 14: STORE SEGMENTATION")
print("=" * 75)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\nSTEP 1: Loading integrated retail dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Integrated dataset not found: {INPUT_FILE}"
    )

df = pd.read_parquet(INPUT_FILE)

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
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

df["Date"] = pd.to_datetime(df["Date"])
df["Weekly_Sales"] = pd.to_numeric(
    df["Weekly_Sales"], errors="coerce"
)

df["Size"] = pd.to_numeric(
    df["Size"], errors="coerce"
)

df["IsHoliday"] = (
    df["IsHoliday"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })
)

df = df.dropna(
    subset=[
        "Store",
        "Dept",
        "Date",
        "Weekly_Sales",
        "Type",
        "Size",
        "IsHoliday"
    ]
)

print(f"Dataset shape: {df.shape}")
print(f"Unique stores: {df['Store'].nunique()}")
print(f"Unique departments: {df['Dept'].nunique()}")
print(
    f"Date range: {df['Date'].min().date()} "
    f"to {df['Date'].max().date()}"
)


# ============================================================
# 3. AGGREGATE SALES AT STORE-WEEK LEVEL
# ============================================================

print("\nSTEP 2: Aggregating department sales into store-week sales...")

store_weekly = (
    df.groupby(
        ["Store", "Date"],
        as_index=False
    )
    .agg(
        Weekly_Store_Sales=("Weekly_Sales", "sum"),
        IsHoliday=("IsHoliday", "first")
    )
)

print(f"Store-week observations: {len(store_weekly):,}")


# ============================================================
# 4. CREATE STORE-LEVEL SEGMENTATION FEATURES
# ============================================================

print("\nSTEP 3: Creating store-level segmentation features...")

sales_metrics = (
    store_weekly.groupby("Store")
    .agg(
        Total_Sales=("Weekly_Store_Sales", "sum"),
        Average_Weekly_Sales=("Weekly_Store_Sales", "mean"),
        Median_Weekly_Sales=("Weekly_Store_Sales", "median"),
        Weekly_Sales_Std=("Weekly_Store_Sales", "std"),
        Minimum_Weekly_Sales=("Weekly_Store_Sales", "min"),
        Maximum_Weekly_Sales=("Weekly_Store_Sales", "max"),
        Number_of_Weeks=("Date", "nunique")
    )
)

sales_metrics["Sales_CV"] = (
    sales_metrics["Weekly_Sales_Std"]
    / sales_metrics["Average_Weekly_Sales"].abs().replace(0, np.nan)
)

sales_metrics["Sales_CV"] = (
    sales_metrics["Sales_CV"].replace(
        [np.inf, -np.inf], np.nan
    )
)

# Holiday and non-holiday average weekly store sales.
holiday_metrics = (
    store_weekly.groupby(["Store", "IsHoliday"])
    ["Weekly_Store_Sales"]
    .mean()
    .unstack()
)

holiday_metrics = holiday_metrics.rename(
    columns={
        False: "Average_NonHoliday_Sales",
        True: "Average_Holiday_Sales"
    }
)

for column in [
    "Average_NonHoliday_Sales",
    "Average_Holiday_Sales"
]:
    if column not in holiday_metrics.columns:
        holiday_metrics[column] = np.nan

holiday_metrics["Holiday_Sales_Uplift_Pct"] = (
    (
        holiday_metrics["Average_Holiday_Sales"]
        - holiday_metrics["Average_NonHoliday_Sales"]
    )
    / holiday_metrics["Average_NonHoliday_Sales"].abs().replace(
        0, np.nan
    )
) * 100

# Store-level attributes.
store_attributes = (
    df.groupby("Store")
    .agg(
        Store_Type=("Type", "first"),
        Store_Size=("Size", "first"),
        Department_Count=("Dept", "nunique")
    )
)

# Combine store-level features.
store_features = (
    sales_metrics
    .join(holiday_metrics)
    .join(store_attributes)
)

store_features = store_features.replace(
    [np.inf, -np.inf], np.nan
)

# Calculate weekly sales per unit of store size.
store_features["Average_Weekly_Sales_Per_Size"] = (
    store_features["Average_Weekly_Sales"]
    / store_features["Store_Size"].replace(0, np.nan)
)

# Remove stores with unusable segmentation features.
store_features = store_features.dropna(
    subset=[
        "Average_Weekly_Sales",
        "Weekly_Sales_Std",
        "Sales_CV",
        "Average_Weekly_Sales_Per_Size",
        "Store_Size",
        "Department_Count",
        "Store_Type"
    ]
)

print(f"Stores available for segmentation: {len(store_features)}")

if len(store_features) < MAX_CLUSTERS + 1:
    raise ValueError(
        "Insufficient stores for the configured clustering range."
    )

# Save original business features for interpretation.
store_features.reset_index().to_csv(
    REPORT_DIR / "store_level_features.csv",
    index=False
)


# ============================================================
# 5. PREPARE CLUSTERING FEATURES
# ============================================================

print("\nSTEP 4: Preparing clustering variables...")

# Log transformations reduce the influence of highly skewed
# positive scale variables.
clustering_data = pd.DataFrame(index=store_features.index)

clustering_data["Log_Average_Weekly_Sales"] = np.log1p(
    store_features["Average_Weekly_Sales"].clip(lower=0)
)

clustering_data["Log_Store_Size"] = np.log1p(
    store_features["Store_Size"].clip(lower=0)
)

clustering_data["Sales_CV"] = store_features["Sales_CV"]

clustering_data["Holiday_Sales_Uplift_Pct"] = (
    store_features["Holiday_Sales_Uplift_Pct"]
)

clustering_data["Log_Department_Count"] = np.log1p(
    store_features["Department_Count"].clip(lower=0)
)

clustering_data["Log_Sales_Per_Size"] = np.log1p(
    store_features["Average_Weekly_Sales_Per_Size"].clip(lower=0)
)

# One-hot encode store type.
type_dummies = pd.get_dummies(
    store_features["Store_Type"],
    prefix="Store_Type",
    dtype=int
)

clustering_data = pd.concat(
    [clustering_data, type_dummies],
    axis=1
)

# Replace any remaining missing or infinite values.
clustering_data = clustering_data.replace(
    [np.inf, -np.inf], np.nan
)

if clustering_data.isna().any().any():
    raise ValueError(
        "Missing values remain in the clustering feature matrix. "
        "Inspect store_level_features.csv."
    )

feature_columns = clustering_data.columns.tolist()

scaler = StandardScaler()

X_scaled = scaler.fit_transform(clustering_data)

print(f"Clustering feature count: {len(feature_columns)}")
print(f"Clustering matrix shape: {X_scaled.shape}")


# ============================================================
# 6. FIND A SUITABLE NUMBER OF CLUSTERS
# ============================================================

print("\nSTEP 5: Evaluating candidate cluster counts...")

silhouette_results = []

for k in range(MIN_CLUSTERS, MAX_CLUSTERS + 1):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": float(score),
        "Inertia": float(model.inertia_)
    })

    print(
        f"K = {k} | "
        f"Silhouette Score = {score:.4f} | "
        f"Inertia = {model.inertia_:.2f}"
    )

silhouette_df = pd.DataFrame(silhouette_results)

silhouette_df.to_csv(
    REPORT_DIR / "silhouette_scores.csv",
    index=False
)

# Select the candidate with the highest silhouette score.
best_k = int(
    silhouette_df.loc[
        silhouette_df["Silhouette_Score"].idxmax(),
        "Number_of_Clusters"
    ]
)

print(f"\nSelected number of clusters: {best_k}")


# ============================================================
# 7. TRAIN FINAL K-MEANS MODEL
# ============================================================

print("\nSTEP 6: Fitting final K-Means model...")

final_model = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=20,
    max_iter=500
)

cluster_labels = final_model.fit_predict(X_scaled)

store_features["Cluster"] = cluster_labels

cluster_sizes = (
    store_features["Cluster"]
    .value_counts()
    .sort_index()
)

print("\nStore count by cluster:")

for cluster, count in cluster_sizes.items():
    print(f"Cluster {cluster}: {count} stores")


# ============================================================
# 8. CREATE CLUSTER PROFILES
# ============================================================

print("\nSTEP 7: Creating cluster profiles...")

profile_columns = [
    "Total_Sales",
    "Average_Weekly_Sales",
    "Median_Weekly_Sales",
    "Weekly_Sales_Std",
    "Sales_CV",
    "Average_Holiday_Sales",
    "Average_NonHoliday_Sales",
    "Holiday_Sales_Uplift_Pct",
    "Store_Size",
    "Average_Weekly_Sales_Per_Size",
    "Department_Count",
    "Number_of_Weeks"
]

cluster_profile = (
    store_features.groupby("Cluster")[profile_columns]
    .mean()
    .round(4)
)

cluster_profile["Number_of_Stores"] = cluster_sizes

cluster_profile.to_csv(
    REPORT_DIR / "cluster_profiles.csv"
)

print("\nCluster profile:")
print(cluster_profile.to_string())


# Store type composition within each cluster.
type_distribution = pd.crosstab(
    store_features["Cluster"],
    store_features["Store_Type"],
    normalize="index"
) * 100

type_distribution = type_distribution.round(2)

type_distribution.to_csv(
    REPORT_DIR / "cluster_store_type_distribution.csv"
)


# ============================================================
# 9. SAVE STORE-LEVEL CLUSTER ASSIGNMENTS
# ============================================================

print("\nSTEP 8: Saving store-level cluster assignments...")

store_assignments = store_features.reset_index()

store_assignments = store_assignments.sort_values(
    ["Cluster", "Store"]
)

store_assignments.to_csv(
    REPORT_DIR / "store_cluster_assignments.csv",
    index=False
)

print(
    f"Saved assignments for "
    f"{len(store_assignments)} stores."
)


# ============================================================
# 10. PCA FOR VISUALIZATION
# ============================================================

print("\nSTEP 9: Applying PCA for visualization...")

pca = PCA(
    n_components=2,
    random_state=RANDOM_STATE
)

pca_coordinates = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    pca_coordinates,
    columns=["PCA_1", "PCA_2"],
    index=store_features.index
)

pca_df["Cluster"] = cluster_labels

pca_df.reset_index().to_csv(
    REPORT_DIR / "store_pca_coordinates.csv",
    index=False
)

explained_variance = pca.explained_variance_ratio_

print(
    "PCA explained variance: "
    f"{explained_variance.sum() * 100:.2f}%"
)


# ============================================================
# 11. VISUALIZATION: SILHOUETTE SCORES
# ============================================================

print("\nSTEP 10: Creating visualizations...")

plt.figure(figsize=(9, 5))

plt.plot(
    silhouette_df["Number_of_Clusters"],
    silhouette_df["Silhouette_Score"],
    marker="o"
)

plt.xticks(
    silhouette_df["Number_of_Clusters"]
)

plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score by Number of Clusters")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "silhouette_score_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. VISUALIZATION: PCA CLUSTER DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 7))

for cluster in sorted(pca_df["Cluster"].unique()):

    subset = pca_df[
        pca_df["Cluster"] == cluster
    ]

    plt.scatter(
        subset["PCA_1"],
        subset["PCA_2"],
        label=f"Cluster {cluster}",
        s=90,
        alpha=0.8
    )

    # Label points with store IDs.
    for store_id, row in subset.iterrows():
        plt.annotate(
            str(store_id),
            (row["PCA_1"], row["PCA_2"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points"
        )

plt.xlabel(
    f"PCA 1 ({explained_variance[0] * 100:.1f}% variance)"
)

plt.ylabel(
    f"PCA 2 ({explained_variance[1] * 100:.1f}% variance)"
)

plt.title("Retail Store Segmentation Using K-Means")
plt.legend(title="Cluster")
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "store_segmentation_pca.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. VISUALIZATION: CLUSTER FEATURE PROFILES
# ============================================================

profile_chart_columns = [
    "Average_Weekly_Sales",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Store_Size",
    "Average_Weekly_Sales_Per_Size"
]

# Normalize profile columns for comparison in one chart.
profile_chart_data = cluster_profile[
    profile_chart_columns
].copy()

profile_chart_data = (
    profile_chart_data - profile_chart_data.min()
) / (
    profile_chart_data.max() - profile_chart_data.min()
).replace(0, 1)

ax = profile_chart_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Normalized Store Cluster Profiles")
ax.set_xlabel("Cluster")
ax.set_ylabel("Min-Max Scaled Average")
ax.legend(
    title="Business Metric",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "cluster_profile_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 14. VISUALIZATION: STORE TYPE COMPOSITION
# ============================================================

type_distribution.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.title("Store Type Composition Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Percentage of Stores")
plt.legend(title="Store Type")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "cluster_store_type_composition.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. SAVE MODEL AND SCALER
# ============================================================

print("\nSTEP 11: Saving clustering model...")

model_bundle = {
    "model": final_model,
    "scaler": scaler,
    "pca": pca,
    "feature_columns": feature_columns,
    "best_k": best_k,
    "random_state": RANDOM_STATE,
    "clustering_method": "KMeans",
    "input_feature_definitions": {
        "Log_Average_Weekly_Sales":
            "Log-transformed average weekly store sales",
        "Log_Store_Size":
            "Log-transformed physical store size",
        "Sales_CV":
            "Weekly sales standard deviation divided by absolute mean",
        "Holiday_Sales_Uplift_Pct":
            "Difference between average holiday and non-holiday "
            "weekly store sales, divided by absolute non-holiday mean",
        "Log_Department_Count":
            "Log-transformed number of departments",
        "Log_Sales_Per_Size":
            "Log-transformed average weekly sales divided by store size",
        "Store_Type_*":
            "One-hot encoded store type"
    }
}

joblib.dump(
    model_bundle,
    MODEL_DIR / "store_segmentation_model.joblib"
)


# ============================================================
# 16. GENERATE FINAL REPORT
# ============================================================

print("\nSTEP 12: Generating segmentation report...")

report = {
    "project": "Integrated Retail Analytics for Store Optimization",
    "phase": "Store Segmentation",
    "method": "K-Means Clustering",
    "input_dataset": str(INPUT_FILE),
    "number_of_stores": int(len(store_features)),
    "number_of_clustering_features": int(len(feature_columns)),
    "feature_columns": feature_columns,
    "candidate_cluster_evaluation": silhouette_results,
    "selected_number_of_clusters": best_k,
    "selected_model_silhouette_score": float(
        silhouette_df.loc[
            silhouette_df["Number_of_Clusters"] == best_k,
            "Silhouette_Score"
        ].iloc[0]
    ),
    "pca_explained_variance_ratio": [
        float(value) for value in explained_variance
    ],
    "pca_total_explained_variance_pct": float(
        explained_variance.sum() * 100
    ),
    "cluster_sizes": {
        str(cluster): int(count)
        for cluster, count in cluster_sizes.items()
    },
    "cluster_profiles": {
        str(cluster): {
            metric: (
                float(value)
                if pd.notna(value)
                else None
            )
            for metric, value in row.items()
        }
        for cluster, row in cluster_profile.iterrows()
    },
    "limitations": [
        "Segmentation is exploratory and depends on selected features.",
        "K-Means assumes Euclidean distance and favors compact clusters.",
        "Store-level averages may hide department-level differences.",
        "Holiday uplift is descriptive and does not establish causality.",
        "Silhouette score is an internal clustering metric, not "
        "business validation.",
        "The selected cluster count is the best among the tested "
        "candidate values, not necessarily a globally optimal solution.",
        "PCA is used for visualization and may not preserve all "
        "dimensions of the original feature space."
    ],
    "output_files": [
        "reports/store_level_features.csv",
        "reports/silhouette_scores.csv",
        "reports/cluster_profiles.csv",
        "reports/cluster_store_type_distribution.csv",
        "reports/store_cluster_assignments.csv",
        "reports/store_pca_coordinates.csv",
        "charts/silhouette_score_comparison.png",
        "charts/store_segmentation_pca.png",
        "charts/cluster_profile_comparison.png",
        "charts/cluster_store_type_composition.png",
        "models/store_segmentation_model.joblib"
    ]
}

with open(
    REPORT_DIR / "store_segmentation_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("STORE SEGMENTATION COMPLETED SUCCESSFULLY")
print("=" * 75)

print(f"Stores segmented: {len(store_features)}")
print(f"Selected clusters: {best_k}")

print("\nCluster sizes:")

for cluster, count in cluster_sizes.items():
    print(f"  Cluster {cluster}: {count} stores")

print("\nSilhouette score:")
print(
    silhouette_df.loc[
        silhouette_df["Number_of_Clusters"] == best_k,
        "Silhouette_Score"
    ].iloc[0]
)

print("\nPCA explained variance:")
print(
    f"{explained_variance.sum() * 100:.2f}%"
)

print("\nOutput directory:")
print(OUTPUT_ROOT)

print("\nSaved model:")
print(MODEL_DIR / "store_segmentation_model.joblib")

print("\nNext step: Review the cluster profiles and visualizations.")
print("=" * 75)