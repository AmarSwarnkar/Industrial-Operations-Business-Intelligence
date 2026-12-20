"""
PHASE 15: BEHAVIORAL STORE SEGMENTATION

Project:
Integrated Retail Analytics for Store Optimization

Objective:
Identify behavioral differences between retail stores without
directly including store type or physical store size as independent
clustering variables.

Methodology:
1. Aggregate department sales into store-week sales.
2. Engineer behavioral store-level features.
3. Standardize behavioral features.
4. Evaluate K-Means cluster counts using Silhouette Score.
5. Fit the selected K-Means model.
6. Generate store assignments and cluster profiles.
7. Compare behavioral clusters with existing store types.
8. Visualize clusters using PCA.

Important:
This is exploratory unsupervised learning.
Clusters do not establish causality or prove business performance.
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
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "integrated_retail_data.parquet"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_store_segmentation"
)

CHART_DIR = OUTPUT_ROOT / "charts"
REPORT_DIR = OUTPUT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

for directory in [CHART_DIR, REPORT_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

MIN_CLUSTERS = 2
MAX_CLUSTERS = 6

print("=" * 75)
print("PHASE 15: BEHAVIORAL STORE SEGMENTATION")
print("=" * 75)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\nSTEP 1: Loading integrated retail dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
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
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["Date"] = pd.to_datetime(df["Date"])

df["Weekly_Sales"] = pd.to_numeric(
    df["Weekly_Sales"],
    errors="coerce"
)

df["Size"] = pd.to_numeric(
    df["Size"],
    errors="coerce"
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
        "Date",
        "Weekly_Sales",
        "IsHoliday",
        "Type",
        "Size"
    ]
)

print(f"Dataset shape: {df.shape}")
print(f"Number of stores: {df['Store'].nunique()}")
print(f"Number of departments: {df['Dept'].nunique()}")
print(
    f"Date range: {df['Date'].min().date()} "
    f"to {df['Date'].max().date()}"
)


# ============================================================
# 3. AGGREGATE STORE-WEEK SALES
# ============================================================

print("\nSTEP 2: Aggregating sales at store-week level...")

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

store_weekly = store_weekly.sort_values(
    ["Store", "Date"]
)

print(
    f"Store-week observations: "
    f"{len(store_weekly):,}"
)


# ============================================================
# 4. ENGINEER BEHAVIORAL FEATURES
# ============================================================

print("\nSTEP 3: Engineering behavioral features...")

# Store-level average weekly sales and variability.
sales_profile = (
    store_weekly.groupby("Store")
    .agg(
        Total_Sales=("Weekly_Store_Sales", "sum"),
        Average_Weekly_Sales=("Weekly_Store_Sales", "mean"),
        Median_Weekly_Sales=("Weekly_Store_Sales", "median"),
        Weekly_Sales_Std=("Weekly_Store_Sales", "std"),
        Number_of_Weeks=("Date", "nunique")
    )
)

# Sales coefficient of variation.
sales_profile["Sales_CV"] = (
    sales_profile["Weekly_Sales_Std"]
    / sales_profile["Average_Weekly_Sales"].abs().replace(
        0, np.nan
    )
)

# Holiday response.
holiday_profile = (
    store_weekly.groupby(["Store", "IsHoliday"])
    ["Weekly_Store_Sales"]
    .mean()
    .unstack()
)

holiday_profile = holiday_profile.rename(
    columns={
        False: "Average_NonHoliday_Sales",
        True: "Average_Holiday_Sales"
    }
)

for column in [
    "Average_NonHoliday_Sales",
    "Average_Holiday_Sales"
]:
    if column not in holiday_profile.columns:
        holiday_profile[column] = np.nan

holiday_profile["Holiday_Sales_Uplift_Pct"] = (
    (
        holiday_profile["Average_Holiday_Sales"]
        - holiday_profile["Average_NonHoliday_Sales"]
    )
    / holiday_profile["Average_NonHoliday_Sales"].abs().replace(
        0, np.nan
    )
) * 100


# ------------------------------------------------------------
# 4A. SALES EFFICIENCY
# ------------------------------------------------------------

# Store size is used only to normalize sales.
# It is not included as an independent clustering feature.

store_size = (
    df.groupby("Store")["Size"]
    .first()
)

sales_profile["Store_Size_Reference"] = store_size

sales_profile["Average_Weekly_Sales_Per_Size"] = (
    sales_profile["Average_Weekly_Sales"]
    / sales_profile["Store_Size_Reference"].replace(0, np.nan)
)


# ------------------------------------------------------------
# 4B. SALES TREND
# ------------------------------------------------------------

print("Calculating normalized annual sales trends...")

trend_records = []

for store_id, group in store_weekly.groupby("Store"):

    group = group.sort_values("Date").copy()

    # Express elapsed time in weeks.
    elapsed_weeks = (
        (group["Date"] - group["Date"].min()).dt.days
        / 7.0
    ).to_numpy()

    sales_values = group[
        "Weekly_Store_Sales"
    ].to_numpy()

    mean_sales = np.mean(sales_values)

    if len(group) < 3 or abs(mean_sales) < 1e-10:
        trend_pct = np.nan

    else:
        slope = np.polyfit(
            elapsed_weeks,
            sales_values,
            deg=1
        )[0]

        # Approximate percentage change per 52 weeks.
        trend_pct = (
            slope * 52 / abs(mean_sales)
        ) * 100

    trend_records.append({
        "Store": store_id,
        "Annualized_Sales_Trend_Pct": trend_pct
    })

trend_profile = pd.DataFrame(trend_records).set_index("Store")


# ============================================================
# 5. COMBINE STORE PROFILES
# ============================================================

print("\nSTEP 4: Combining store-level features...")

store_features = (
    sales_profile
    .join(holiday_profile)
    .join(trend_profile)
)

# Retain store type only for later interpretation.
# It is NOT used in clustering.
store_type = (
    df.groupby("Store")["Type"]
    .first()
)

store_features["Store_Type"] = store_type

store_features = store_features.replace(
    [np.inf, -np.inf],
    np.nan
)

behavioral_features = [
    "Average_Weekly_Sales_Per_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct"
]

missing_summary = (
    store_features[behavioral_features]
    .isna()
    .sum()
)

print("\nMissing behavioral features:")
print(missing_summary.to_string())

if store_features[behavioral_features].isna().any().any():
    raise ValueError(
        "Missing behavioral features detected. "
        "Inspect the feature calculations before clustering."
    )

if (store_features["Average_Weekly_Sales_Per_Size"] < 0).any():
    raise ValueError(
        "Negative sales efficiency detected. "
        "Investigate the underlying store sales."
    )

print(
    f"\nStores available for behavioral segmentation: "
    f"{len(store_features)}"
)


# Save the full feature table for auditing.
store_features.reset_index().to_csv(
    REPORT_DIR / "behavioral_store_features.csv",
    index=False
)


# ============================================================
# 6. PREPARE CLUSTERING MATRIX
# ============================================================

print("\nSTEP 5: Preparing behavioral clustering matrix...")

# Only the four behavioral variables are used.
# Store_Type and Store_Size are excluded.

clustering_data = store_features[
    behavioral_features
].copy()

# Log transformation for positive sales efficiency.
clustering_data[
    "Average_Weekly_Sales_Per_Size"
] = np.log1p(
    clustering_data["Average_Weekly_Sales_Per_Size"]
)

# Standardize all behavioral variables.
scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    clustering_data
)

print(
    f"Behavioral feature count: "
    f"{len(behavioral_features)}"
)

print(
    f"Clustering matrix shape: "
    f"{X_scaled.shape}"
)

print("\nFeatures used:")
for feature in behavioral_features:
    print(f"- {feature}")


# ============================================================
# 7. EVALUATE CANDIDATE CLUSTER COUNTS
# ============================================================

print("\nSTEP 6: Evaluating candidate cluster counts...")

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
        "Inertia": float(model.inertia_),
        "Minimum_Cluster_Size": int(
            pd.Series(labels).value_counts().min()
        )
    })

    print(
        f"K = {k} | "
        f"Silhouette Score = {score:.4f} | "
        f"Inertia = {model.inertia_:.2f} | "
        f"Smallest Cluster = "
        f"{pd.Series(labels).value_counts().min()}"
    )

silhouette_df = pd.DataFrame(
    silhouette_results
)

silhouette_df.to_csv(
    REPORT_DIR / "behavioral_silhouette_scores.csv",
    index=False
)

best_k = int(
    silhouette_df.loc[
        silhouette_df["Silhouette_Score"].idxmax(),
        "Number_of_Clusters"
    ]
)

print(
    f"\nBest candidate based on Silhouette Score: "
    f"{best_k}"
)


# ============================================================
# 8. FIT FINAL BEHAVIORAL MODEL
# ============================================================

print("\nSTEP 7: Fitting final behavioral K-Means model...")

final_model = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=20,
    max_iter=500
)

cluster_labels = final_model.fit_predict(
    X_scaled
)

store_features["Behavioral_Cluster"] = cluster_labels

cluster_sizes = (
    store_features["Behavioral_Cluster"]
    .value_counts()
    .sort_index()
)

print("\nBehavioral cluster sizes:")

for cluster, count in cluster_sizes.items():
    print(
        f"Cluster {cluster}: {count} stores"
    )


# ============================================================
# 9. CREATE BEHAVIORAL CLUSTER PROFILES
# ============================================================

print("\nSTEP 8: Creating behavioral cluster profiles...")

profile_columns = [
    "Total_Sales",
    "Average_Weekly_Sales",
    "Median_Weekly_Sales",
    "Weekly_Sales_Std",
    "Sales_CV",
    "Average_Weekly_Sales_Per_Size",
    "Average_Holiday_Sales",
    "Average_NonHoliday_Sales",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct",
    "Store_Size_Reference",
    "Number_of_Weeks"
]

cluster_profile = (
    store_features.groupby("Behavioral_Cluster")
    [profile_columns]
    .mean()
    .round(4)
)

cluster_profile["Number_of_Stores"] = cluster_sizes

cluster_profile.to_csv(
    REPORT_DIR / "behavioral_cluster_profiles.csv"
)

print("\nBehavioral cluster profiles:")
print(cluster_profile.to_string())


# ============================================================
# 10. COMPARE CLUSTERS WITH EXISTING STORE TYPES
# ============================================================

print("\nSTEP 9: Comparing behavioral clusters with store types...")

type_distribution = pd.crosstab(
    store_features["Behavioral_Cluster"],
    store_features["Store_Type"],
    normalize="index"
) * 100

type_distribution = type_distribution.round(2)

type_distribution.to_csv(
    REPORT_DIR / "behavioral_cluster_store_type_distribution.csv"
)

print("\nStore type composition within behavioral clusters:")
print(type_distribution.to_string())

# Also calculate how each existing type is distributed
# across the behavioral clusters.
type_cluster_distribution = pd.crosstab(
    store_features["Store_Type"],
    store_features["Behavioral_Cluster"],
    normalize="index"
) * 100

type_cluster_distribution = type_cluster_distribution.round(2)

type_cluster_distribution.to_csv(
    REPORT_DIR / "store_type_behavioral_cluster_distribution.csv"
)

print("\nBehavioral cluster distribution within each store type:")
print(type_cluster_distribution.to_string())


# ============================================================
# 11. SAVE STORE-LEVEL ASSIGNMENTS
# ============================================================

print("\nSTEP 10: Saving store-level behavioral assignments...")

assignments = store_features.reset_index()

assignments = assignments.sort_values(
    ["Behavioral_Cluster", "Store"]
)

assignments.to_csv(
    REPORT_DIR / "behavioral_store_cluster_assignments.csv",
    index=False
)

print(
    f"Saved assignments for {len(assignments)} stores."
)


# ============================================================
# 12. PCA VISUALIZATION
# ============================================================

print("\nSTEP 11: Performing PCA visualization...")

pca = PCA(
    n_components=2
)

pca_coordinates = pca.fit_transform(
    X_scaled
)

pca_df = pd.DataFrame(
    pca_coordinates,
    columns=["PCA_1", "PCA_2"],
    index=store_features.index
)

pca_df["Behavioral_Cluster"] = cluster_labels
pca_df["Store_Type"] = store_features["Store_Type"]

pca_df.reset_index().to_csv(
    REPORT_DIR / "behavioral_store_pca_coordinates.csv",
    index=False
)

explained_variance = pca.explained_variance_ratio_

print(
    f"PCA explained variance: "
    f"{explained_variance.sum() * 100:.2f}%"
)


# ============================================================
# 13. CHART: SILHOUETTE SCORE COMPARISON
# ============================================================

print("\nSTEP 12: Generating charts...")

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
plt.title("Behavioral Segmentation: Silhouette Score")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "behavioral_silhouette_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 14. CHART: BEHAVIORAL PCA
# ============================================================

plt.figure(figsize=(10, 7))

for cluster in sorted(
    pca_df["Behavioral_Cluster"].unique()
):

    subset = pca_df[
        pca_df["Behavioral_Cluster"] == cluster
    ]

    plt.scatter(
        subset["PCA_1"],
        subset["PCA_2"],
        label=f"Cluster {cluster}",
        s=90,
        alpha=0.8
    )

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

plt.title("Behavioral Store Segmentation")
plt.legend(title="Behavioral Cluster")
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "behavioral_store_segmentation_pca.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. CHART: BEHAVIORAL CLUSTER PROFILES
# ============================================================

chart_columns = [
    "Average_Weekly_Sales_Per_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct"
]

chart_data = cluster_profile[
    chart_columns
].copy()

# Min-max normalization for visualization only.
# Original values remain unchanged in the CSV report.

minimums = chart_data.min()
ranges = chart_data.max() - chart_data.min()

normalized_chart_data = (
    chart_data - minimums
) / ranges.replace(0, 1)

ax = normalized_chart_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Normalized Behavioral Cluster Profiles")
ax.set_xlabel("Behavioral Cluster")
ax.set_ylabel("Min-Max Scaled Average")

ax.legend(
    title="Behavioral Feature",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "behavioral_cluster_profile_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 16. CHART: STORE TYPE COMPOSITION
# ============================================================

type_distribution.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.title(
    "Existing Store Type Composition Within "
    "Behavioral Clusters"
)

plt.xlabel("Behavioral Cluster")
plt.ylabel("Percentage of Stores")
plt.legend(title="Existing Store Type")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "behavioral_cluster_store_type_composition.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 17. SAVE MODEL BUNDLE
# ============================================================

print("\nSTEP 13: Saving behavioral segmentation model...")

model_bundle = {
    "model": final_model,
    "scaler": scaler,
    "pca": pca,
    "feature_columns": behavioral_features,
    "best_k": best_k,
    "random_state": RANDOM_STATE,
    "clustering_method": "KMeans",
    "feature_transformations": {
        "Average_Weekly_Sales_Per_Size": "log1p",
        "Sales_CV": "none",
        "Holiday_Sales_Uplift_Pct": "none",
        "Annualized_Sales_Trend_Pct": "none"
    },
    "limitations": [
        "Exploratory clustering with a limited number of stores.",
        "Sales efficiency uses physical store size as a denominator.",
        "Holiday response is descriptive, not causal.",
        "Annualized trend extrapolates a linear trend.",
        "Cluster labels have no intrinsic business meaning."
    ]
}

joblib.dump(
    model_bundle,
    MODEL_DIR / "behavioral_store_segmentation_model.joblib"
)


# ============================================================
# 18. GENERATE FINAL REPORT
# ============================================================

print("\nSTEP 14: Generating final report...")

report = {
    "project": "Integrated Retail Analytics for Store Optimization",
    "phase": "Behavioral Store Segmentation",
    "method": "K-Means Clustering",
    "number_of_stores": int(len(store_features)),
    "number_of_behavioral_features": len(behavioral_features),
    "behavioral_features": behavioral_features,
    "excluded_independent_features": [
        "Store_Type",
        "Store_Size_Reference"
    ],
    "selected_number_of_clusters": best_k,
    "silhouette_evaluation": silhouette_results,
    "selected_silhouette_score": float(
        silhouette_df.loc[
            silhouette_df["Number_of_Clusters"] == best_k,
            "Silhouette_Score"
        ].iloc[0]
    ),
    "cluster_sizes": {
        str(cluster): int(count)
        for cluster, count in cluster_sizes.items()
    },
    "pca_explained_variance_ratio": [
        float(value)
        for value in explained_variance
    ],
    "pca_total_explained_variance_pct": float(
        explained_variance.sum() * 100
    ),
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
    "store_type_composition": {
        str(cluster): {
            str(store_type): float(value)
            for store_type, value in row.items()
        }
        for cluster, row in type_distribution.iterrows()
    },
    "limitations": [
        "Clusters are exploratory and depend on feature selection.",
        "Silhouette Score measures internal separation, not "
        "commercial usefulness.",
        "K-Means favors compact clusters and uses Euclidean distance.",
        "The number of stores is relatively small.",
        "Holiday uplift does not establish a causal holiday effect.",
        "Annualized sales trend assumes a linear trend over the "
        "observed period.",
        "Sales efficiency is normalized by store size but does not "
        "measure profit, margin, or operating cost.",
        "Store type is excluded from model fitting but retained "
        "for post-clustering interpretation."
    ],
    "output_files": [
        "reports/behavioral_store_features.csv",
        "reports/behavioral_silhouette_scores.csv",
        "reports/behavioral_cluster_profiles.csv",
        "reports/behavioral_cluster_store_type_distribution.csv",
        "reports/store_type_behavioral_cluster_distribution.csv",
        "reports/behavioral_store_cluster_assignments.csv",
        "reports/behavioral_store_pca_coordinates.csv",
        "charts/behavioral_silhouette_comparison.png",
        "charts/behavioral_store_segmentation_pca.png",
        "charts/behavioral_cluster_profile_comparison.png",
        "charts/behavioral_cluster_store_type_composition.png",
        "models/behavioral_store_segmentation_model.joblib"
    ]
}

with open(
    REPORT_DIR / "behavioral_store_segmentation_report.json",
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
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("BEHAVIORAL STORE SEGMENTATION COMPLETED")
print("=" * 75)

print(f"Stores segmented: {len(store_features)}")
print(f"Behavioral features: {len(behavioral_features)}")
print(f"Selected clusters: {best_k}")

print("\nCluster sizes:")

for cluster, count in cluster_sizes.items():
    print(f"Cluster {cluster}: {count} stores")

print("\nSelected Silhouette Score:")

print(
    report["selected_silhouette_score"]
)

print("\nPCA explained variance:")

print(
    f"{explained_variance.sum() * 100:.2f}%"
)

print("\nOutput directory:")
print(OUTPUT_ROOT)

print("\nSaved model:")
print(
    MODEL_DIR
    / "behavioral_store_segmentation_model.joblib"
)

print("\nNext step: Compare structural and behavioral segments.")

print("=" * 75)