# ============================================================
# PHASE 16: BEHAVIORAL SEGMENTATION SENSITIVITY ANALYSIS
# ============================================================
# Objective:
# Determine whether behavioral store clusters remain meaningful
# after removing Average_Weekly_Sales_Per_Size.
#
# This tests whether the original segmentation is heavily
# influenced by the store-size-related sales efficiency feature.
#
# Original segmentation remains unchanged.
# ============================================================

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_segmentation_sensitivity"
    / "reports"
)

CHART_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_segmentation_sensitivity"
    / "charts"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "behavioral_store_segmentation_model.joblib"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLUSTER_RANGE = range(2, 7)


# ============================================================
# 2. LOAD ORIGINAL BEHAVIORAL SEGMENTATION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 16: BEHAVIORAL SEGMENTATION SENSITIVITY ANALYSIS")
print("=" * 65)

original_assignments_path = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_store_segmentation"
    / "reports"
    / "behavioral_store_cluster_assignments.csv"
)

original_features_path = (
    PROJECT_ROOT
    / "outputs"
    / "behavioral_store_segmentation"
    / "reports"
    / "behavioral_store_features.csv"
)

if not original_assignments_path.exists():
    raise FileNotFoundError(
        f"Original assignments file not found: "
        f"{original_assignments_path}"
    )

if not original_features_path.exists():
    raise FileNotFoundError(
        f"Original behavioral features file not found: "
        f"{original_features_path}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Original behavioral model not found: {MODEL_PATH}"
    )

original_assignments = pd.read_csv(original_assignments_path)
behavioral_features = pd.read_csv(original_features_path)

original_bundle = joblib.load(MODEL_PATH)

print("\nOriginal assignments loaded:", original_assignments.shape)
print("Behavioral features loaded:", behavioral_features.shape)


# ============================================================
# 3. DEFINE FEATURES
# ============================================================

# Remove the store-size-related sales efficiency feature.

sensitivity_features = [
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct"
]

required_columns = ["Store"] + sensitivity_features

missing_columns = [
    column
    for column in required_columns
    if column not in behavioral_features.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

features = behavioral_features[required_columns].copy()

features[sensitivity_features] = features[
    sensitivity_features
].replace([np.inf, -np.inf], np.nan)

if features.isna().any().any():
    raise ValueError(
        "Missing or infinite values found in sensitivity features. "
        "Resolve them before clustering."
    )

if features["Store"].duplicated().any():
    raise ValueError(
        "Duplicate store identifiers found in behavioral features."
    )

print("\nFeatures used in sensitivity analysis:")

for feature in sensitivity_features:
    print(" -", feature)

print("\nExcluded feature: Average_Weekly_Sales_Per_Size")


# ============================================================
# 4. PREPARE ORIGINAL CLUSTER ASSIGNMENTS
# ============================================================

if "Store" not in original_assignments.columns:
    raise ValueError("Original assignments must contain Store.")

if "Behavioral_Cluster" not in original_assignments.columns:
    raise ValueError(
        "Original assignments must contain Behavioral_Cluster."
    )

original_cluster_map = original_assignments[
    ["Store", "Behavioral_Cluster"]
].copy()

if original_cluster_map["Store"].duplicated().any():
    raise ValueError(
        "Duplicate stores found in original cluster assignments."
    )

comparison_data = features.merge(
    original_cluster_map,
    on="Store",
    how="inner",
    validate="one_to_one"
)

if len(comparison_data) != len(features):
    raise ValueError(
        "Not all stores could be matched to original assignments."
    )

original_labels = comparison_data[
    "Behavioral_Cluster"
].astype(int).to_numpy()

X = comparison_data[sensitivity_features].copy()


# ============================================================
# 5. STANDARDIZE FEATURES
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardization completed.")
print("Number of stores:", len(X_scaled))
print("Number of clustering features:", X_scaled.shape[1])


# ============================================================
# 6. TEST MULTIPLE CLUSTER COUNTS
# ============================================================

results = []
models = {}

print("\n" + "-" * 65)
print("K-MEANS CLUSTER VALIDATION")
print("-" * 65)

for k in CLUSTER_RANGE:

    kmeans = KMeans(
        n_clusters=k,
        n_init=20,
        random_state=RANDOM_STATE
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    cluster_sizes = pd.Series(labels).value_counts()

    result = {
        "K": int(k),
        "Silhouette_Score": float(score),
        "Inertia": float(kmeans.inertia_),
        "Smallest_Cluster_Size": int(cluster_sizes.min()),
        "Largest_Cluster_Size": int(cluster_sizes.max())
    }

    results.append(result)
    models[k] = {
        "model": kmeans,
        "labels": labels
    }

    print(
        f"K={k} | "
        f"Silhouette={score:.4f} | "
        f"Inertia={kmeans.inertia_:.2f} | "
        f"Smallest Cluster={cluster_sizes.min()}"
    )


# ============================================================
# 7. SELECT BEST SILHOUETTE CONFIGURATION
# ============================================================

results_df = pd.DataFrame(results)

best_row = results_df.loc[
    results_df["Silhouette_Score"].idxmax()
]

best_k = int(best_row["K"])

best_model = models[best_k]["model"]
new_labels = models[best_k]["labels"]

print("\nSelected K:", best_k)
print(
    "Best Silhouette Score:",
    round(float(best_row["Silhouette_Score"]), 4)
)


# ============================================================
# 8. CREATE NEW CLUSTER ASSIGNMENTS
# ============================================================

sensitivity_assignments = comparison_data[
    ["Store"]
].copy()

sensitivity_assignments[
    "Original_Behavioral_Cluster"
] = original_labels

sensitivity_assignments[
    "Sensitivity_Cluster"
] = new_labels

# Add the three feature values for interpretation.

sensitivity_assignments = sensitivity_assignments.merge(
    comparison_data[
        ["Store"] + sensitivity_features
    ],
    on="Store",
    how="left",
    validate="one_to_one"
)


# ============================================================
# 9. COMPARE CLUSTER ASSIGNMENTS
# ============================================================

ari = adjusted_rand_score(
    original_labels,
    new_labels
)

print("\n" + "-" * 65)
print("ORIGINAL VS SENSITIVITY CLUSTER COMPARISON")
print("-" * 65)

print(f"Adjusted Rand Index: {ari:.4f}")

print("\nCluster membership comparison:")

membership_table = pd.crosstab(
    sensitivity_assignments["Original_Behavioral_Cluster"],
    sensitivity_assignments["Sensitivity_Cluster"],
    rownames=["Original Cluster"],
    colnames=["Sensitivity Cluster"]
)

print(membership_table)

# ARI is invariant to cluster label numbering.
# 1.0 = identical partition.
# Around 0 = similarity comparable to random agreement.
# Negative = less agreement than expected under the
# corresponding random-partition baseline.


# ============================================================
# 10. CLUSTER PROFILES
# ============================================================

cluster_profiles = (
    sensitivity_assignments
    .groupby("Sensitivity_Cluster")[sensitivity_features]
    .mean()
    .reset_index()
)

cluster_counts = (
    sensitivity_assignments
    .groupby("Sensitivity_Cluster")
    .size()
    .reset_index(name="Number_of_Stores")
)

cluster_profiles = cluster_profiles.merge(
    cluster_counts,
    on="Sensitivity_Cluster",
    how="left"
)

print("\nSensitivity cluster profiles:")
print(cluster_profiles.to_string(index=False))


# ============================================================
# 11. CREATE VISUALIZATIONS
# ============================================================

# Chart 1: Silhouette comparison

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["K"],
    results_df["Silhouette_Score"],
    marker="o"
)

plt.title(
    "Silhouette Scores Without Sales-per-Size Feature"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(CLUSTER_RANGE))
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "sensitivity_silhouette_comparison.png",
    dpi=300
)

plt.close()


# Chart 2: Cluster membership comparison

plt.figure(figsize=(9, 6))

membership_table.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 6)
)

plt.title(
    "Original vs Sensitivity Cluster Membership"
)

plt.xlabel("Original Behavioral Cluster")
plt.ylabel("Number of Stores")

plt.legend(
    title="Sensitivity Cluster"
)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "cluster_membership_comparison.png",
    dpi=300
)

plt.close()


# Chart 3: Cluster profiles

profile_plot = cluster_profiles.set_index(
    "Sensitivity_Cluster"
)[sensitivity_features]

profile_plot.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title(
    "Sensitivity Cluster Profiles"
)

plt.xlabel("Sensitivity Cluster")
plt.ylabel("Average Feature Value")

plt.xticks(rotation=0)
plt.legend(title="Feature")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "sensitivity_cluster_profiles.png",
    dpi=300
)

plt.close()


# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

results_df.to_csv(
    REPORT_DIR / "sensitivity_kmeans_results.csv",
    index=False
)

sensitivity_assignments.to_csv(
    REPORT_DIR / "sensitivity_cluster_assignments.csv",
    index=False
)

membership_table.to_csv(
    REPORT_DIR / "cluster_membership_comparison.csv"
)

cluster_profiles.to_csv(
    REPORT_DIR / "sensitivity_cluster_profiles.csv",
    index=False
)


# ============================================================
# 13. SAVE MODEL BUNDLE
# ============================================================

model_bundle = {
    "model": best_model,
    "scaler": scaler,
    "features": sensitivity_features,
    "best_k": best_k,
    "best_silhouette_score": float(best_row["Silhouette_Score"]),
    "random_state": RANDOM_STATE,
    "excluded_feature": "Average_Weekly_Sales_Per_Size"
}

joblib.dump(
    model_bundle,
    PROJECT_ROOT
    / "models"
    / "behavioral_store_segmentation_sensitivity_model.joblib"
)


# ============================================================
# 14. GENERATE SUMMARY REPORT
# ============================================================

report = {
    "analysis": "Behavioral Store Segmentation Sensitivity Analysis",
    "objective": (
        "Test clustering after excluding "
        "Average_Weekly_Sales_Per_Size."
    ),
    "number_of_stores": int(len(features)),
    "features_used": sensitivity_features,
    "excluded_feature": "Average_Weekly_Sales_Per_Size",
    "cluster_validation": results,
    "selected_k": best_k,
    "selected_silhouette_score": float(
        best_row["Silhouette_Score"]
    ),
    "adjusted_rand_index": float(ari),
    "original_cluster_distribution": {
        str(k): int(v)
        for k, v in pd.Series(original_labels).value_counts().items()
    },
    "sensitivity_cluster_distribution": {
        str(k): int(v)
        for k, v in pd.Series(new_labels).value_counts().items()
    },
    "interpretation_guidance": {
        "high_ari": (
            "A high ARI indicates that the store grouping remains "
            "similar after removing the excluded feature."
        ),
        "low_ari": (
            "A low ARI indicates that removing the feature changes "
            "the cluster membership substantially."
        ),
        "silhouette": (
            "Silhouette measures separation in the current feature "
            "space and should not be treated as proof of business value."
        )
    },
    "limitations": [
        "Only 45 stores are available.",
        "The selected K is the best silhouette among K=2 to K=6 only.",
        "K-Means assumes approximately compact clusters.",
        "Cluster labels are arbitrary identifiers.",
        "The analysis does not establish profitability or causality.",
        "The remaining features may still be associated with store type and size."
    ]
}

with open(
    REPORT_DIR / "behavioral_sensitivity_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("SENSITIVITY ANALYSIS COMPLETED")
print("=" * 65)

print("\nSelected K:", best_k)

print(
    "Sensitivity Silhouette:",
    round(float(best_row["Silhouette_Score"]), 4)
)

print(
    "Adjusted Rand Index:",
    round(float(ari), 4)
)

print("\nReports saved to:")
print(REPORT_DIR)

print("\nCharts saved to:")
print(CHART_DIR)

print("\nModel saved to:")
print(
    PROJECT_ROOT
    / "models"
    / "behavioral_store_segmentation_sensitivity_model.joblib"
)

print("\nExisting behavioral segmentation files were not modified.")

print("\n" + "=" * 65)