import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    get_structural_segmentation_report,
    get_behavioral_segmentation_report,
    get_sensitivity_report
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Store Segmentation",
    page_icon="🏬",
    layout="wide"
)

st.title("🏬 Store Segmentation Analysis")

st.markdown(
    """
    Explore retail store groupings using structural characteristics,
    behavioral performance, and clustering sensitivity analysis.
    """
)


# ============================================================
# LOAD REPORTS
# ============================================================

@st.cache_data
def load_segmentation_reports():

    structural = get_structural_segmentation_report()
    behavioral = get_behavioral_segmentation_report()
    sensitivity = get_sensitivity_report()

    return structural, behavioral, sensitivity


try:

    structural, behavioral, sensitivity = (
        load_segmentation_reports()
    )

except Exception as e:

    st.error(f"Unable to load segmentation reports: {e}")
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_cluster_dataframe(report):

    profiles = report.get("cluster_profiles", {})
    sizes = report.get("cluster_sizes", {})

    rows = []

    for cluster_id, profile in profiles.items():

        row = {
            "Cluster": f"Cluster {cluster_id}",
            "Cluster_ID": int(cluster_id),
            "Number_of_Stores": sizes.get(
                str(cluster_id),
                profile.get("Number_of_Stores", 0)
            )
        }

        row.update(profile)
        rows.append(row)

    return pd.DataFrame(rows)


def create_evaluation_dataframe(report, key):

    records = report.get(key, [])

    return pd.DataFrame(records)


def create_sensitivity_dataframe(report):

    distribution = report.get(
        "sensitivity_cluster_distribution",
        {}
    )

    rows = []

    for cluster, count in distribution.items():

        rows.append({
            "Cluster": f"Cluster {cluster}",
            "Cluster_ID": int(cluster),
            "Number_of_Stores": count
        })

    return pd.DataFrame(rows)


def display_limitations(report):

    limitations = report.get("limitations", [])

    if limitations:

        for limitation in limitations:
            st.markdown(f"- {limitation}")

    else:
        st.info("No limitation details available in this report.")


# ============================================================
# REPORT METRICS
# ============================================================

structural_clusters = structural[
    "selected_number_of_clusters"
]

structural_silhouette = structural[
    "selected_model_silhouette_score"
]

behavioral_clusters = behavioral[
    "selected_number_of_clusters"
]

behavioral_silhouette = behavioral[
    "selected_silhouette_score"
]

sensitivity_clusters = sensitivity["selected_k"]

sensitivity_silhouette = sensitivity[
    "selected_silhouette_score"
]

ari = sensitivity["adjusted_rand_index"]

total_stores = structural["number_of_stores"]


# ============================================================
# OVERVIEW
# ============================================================

st.header("Segmentation Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Stores",
    total_stores
)

c2.metric(
    "Structural Clusters",
    structural_clusters
)

c3.metric(
    "Behavioral Clusters",
    behavioral_clusters
)

c4.metric(
    "Sensitivity Clusters",
    sensitivity_clusters
)

st.divider()


# ============================================================
# STRUCTURAL SEGMENTATION
# ============================================================

st.header("1. Structural Store Segmentation")

st.markdown(
    """
    Structural segmentation groups stores using sales scale,
    store size, sales variability, holiday uplift, department
    coverage, and store-type indicators.
    """
)

structural_col1, structural_col2 = st.columns(2)

with structural_col1:

    st.metric(
        "Selected Clusters",
        structural_clusters
    )

with structural_col2:

    st.metric(
        "Silhouette Score",
        f"{structural_silhouette:.4f}"
    )


structural_profiles = create_cluster_dataframe(
    structural
)

st.subheader("Structural Cluster Distribution")

fig_structural = px.bar(
    structural_profiles,
    x="Cluster",
    y="Number_of_Stores",
    color="Cluster",
    text="Number_of_Stores",
    title="Number of Stores in Each Structural Cluster"
)

fig_structural.update_traces(
    textposition="outside"
)

st.plotly_chart(
    fig_structural,
    width="stretch"
)


st.subheader("Structural Cluster Profiles")

profile_columns = [
    "Cluster",
    "Number_of_Stores",
    "Average_Weekly_Sales",
    "Store_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Average_Weekly_Sales_Per_Size",
    "Department_Count"
]

available_profile_columns = [
    col for col in profile_columns
    if col in structural_profiles.columns
]

st.dataframe(
    structural_profiles[available_profile_columns],
    width="stretch",
    hide_index=True
)


# ============================================================
# STRUCTURAL CLUSTER COMPARISON
# ============================================================

st.subheader("Structural Cluster Performance Comparison")

comparison_metrics = [
    "Average_Weekly_Sales",
    "Store_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Average_Weekly_Sales_Per_Size"
]

selected_metric = st.selectbox(
    "Select a metric to compare",
    options=[
        metric for metric in comparison_metrics
        if metric in structural_profiles.columns
    ],
    key="structural_metric"
)

fig_metric = px.bar(
    structural_profiles,
    x="Cluster",
    y=selected_metric,
    color="Cluster",
    text_auto=".2f",
    title=f"{selected_metric} Across Structural Clusters"
)

st.plotly_chart(
    fig_metric,
    width="stretch"
)


# ============================================================
# STRUCTURAL SILHOUETTE ANALYSIS
# ============================================================

st.subheader("Structural Cluster Validation")

structural_evaluation = create_evaluation_dataframe(
    structural,
    "candidate_cluster_evaluation"
)

if not structural_evaluation.empty:

    fig_validation = px.line(
        structural_evaluation,
        x="Number_of_Clusters",
        y="Silhouette_Score",
        markers=True,
        title="Structural Silhouette Score Across Candidate K"
    )

    fig_validation.add_vline(
        x=structural_clusters,
        line_dash="dash",
        annotation_text="Selected K"
    )

    st.plotly_chart(
        fig_validation,
        width="stretch"
    )


st.info(
    f"The selected structural model uses {structural_clusters} clusters "
    f"with a silhouette score of {structural_silhouette:.4f}. "
    "This was the highest score among the tested candidate values."
)


# ============================================================
# BEHAVIORAL SEGMENTATION
# ============================================================

st.divider()

st.header("2. Behavioral Store Segmentation")

st.markdown(
    """
    Behavioral segmentation excludes store type and store size
    as independent clustering inputs. It focuses on sales efficiency,
    sales variability, holiday response, and annualized sales trend.
    """
)

behavioral_col1, behavioral_col2 = st.columns(2)

with behavioral_col1:

    st.metric(
        "Selected Behavioral Clusters",
        behavioral_clusters
    )

with behavioral_col2:

    st.metric(
        "Behavioral Silhouette Score",
        f"{behavioral_silhouette:.4f}"
    )


behavioral_profiles = create_cluster_dataframe(
    behavioral
)

st.subheader("Behavioral Cluster Distribution")

fig_behavioral = px.bar(
    behavioral_profiles,
    x="Cluster",
    y="Number_of_Stores",
    color="Cluster",
    text="Number_of_Stores",
    title="Store Distribution Across Behavioral Clusters"
)

fig_behavioral.update_traces(
    textposition="outside"
)

st.plotly_chart(
    fig_behavioral,
    width="stretch"
)


st.subheader("Behavioral Cluster Profiles")

behavioral_columns = [
    "Cluster",
    "Number_of_Stores",
    "Average_Weekly_Sales",
    "Average_Weekly_Sales_Per_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct"
]

available_behavioral_columns = [
    col for col in behavioral_columns
    if col in behavioral_profiles.columns
]

st.dataframe(
    behavioral_profiles[available_behavioral_columns],
    width="stretch",
    hide_index=True
)


# ============================================================
# BEHAVIORAL METRIC COMPARISON
# ============================================================

st.subheader("Behavioral Cluster Comparison")

behavioral_metrics = [
    "Average_Weekly_Sales_Per_Size",
    "Sales_CV",
    "Holiday_Sales_Uplift_Pct",
    "Annualized_Sales_Trend_Pct"
]

selected_behavioral_metric = st.selectbox(
    "Choose a behavioral metric",
    options=[
        metric for metric in behavioral_metrics
        if metric in behavioral_profiles.columns
    ],
    key="behavioral_metric"
)

fig_behavioral_metric = px.bar(
    behavioral_profiles,
    x="Cluster",
    y=selected_behavioral_metric,
    color="Cluster",
    text_auto=".2f",
    title=f"{selected_behavioral_metric} by Behavioral Cluster"
)

st.plotly_chart(
    fig_behavioral_metric,
    width="stretch"
)


# ============================================================
# STORE TYPE COMPOSITION
# ============================================================

st.subheader("Store Type Composition by Behavioral Cluster")

type_composition = behavioral.get(
    "store_type_composition",
    {}
)

composition_rows = []

for cluster, distribution in type_composition.items():

    for store_type, percentage in distribution.items():

        composition_rows.append({
            "Cluster": f"Cluster {cluster}",
            "Store_Type": store_type,
            "Percentage": percentage
        })


composition_df = pd.DataFrame(composition_rows)

if not composition_df.empty:

    fig_composition = px.bar(
        composition_df,
        x="Cluster",
        y="Percentage",
        color="Store_Type",
        barmode="stack",
        text_auto=".1f",
        title="Store Type Composition Within Behavioral Clusters"
    )

    fig_composition.update_layout(
        yaxis_title="Percentage (%)"
    )

    st.plotly_chart(
        fig_composition,
        width="stretch"
    )


# ============================================================
# BEHAVIORAL SILHOUETTE ANALYSIS
# ============================================================

st.subheader("Behavioral Cluster Validation")

behavioral_evaluation = create_evaluation_dataframe(
    behavioral,
    "silhouette_evaluation"
)

if not behavioral_evaluation.empty:

    fig_behavioral_validation = px.line(
        behavioral_evaluation,
        x="Number_of_Clusters",
        y="Silhouette_Score",
        markers=True,
        title="Behavioral Silhouette Score Across Candidate K"
    )

    fig_behavioral_validation.add_vline(
        x=behavioral_clusters,
        line_dash="dash",
        annotation_text="Selected K"
    )

    st.plotly_chart(
        fig_behavioral_validation,
        width="stretch"
    )


# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================

st.divider()

st.header("3. Behavioral Segmentation Sensitivity Analysis")

st.markdown(
    """
    This analysis tests whether the behavioral segmentation changes
    after removing Average_Weekly_Sales_Per_Size from the clustering
    features.
    """
)

s1, s2, s3 = st.columns(3)

s1.metric(
    "Selected K",
    sensitivity_clusters
)

s2.metric(
    "Sensitivity Silhouette",
    f"{sensitivity_silhouette:.4f}"
)

s3.metric(
    "Adjusted Rand Index",
    f"{ari:.4f}"
)


st.subheader("Sensitivity Cluster Distribution")

sensitivity_profiles = create_sensitivity_dataframe(
    sensitivity
)

fig_sensitivity = px.bar(
    sensitivity_profiles,
    x="Cluster",
    y="Number_of_Stores",
    color="Cluster",
    text="Number_of_Stores",
    title="Store Distribution After Feature Removal"
)

fig_sensitivity.update_traces(
    textposition="outside"
)

st.plotly_chart(
    fig_sensitivity,
    width="stretch"
)


# ============================================================
# SENSITIVITY VALIDATION
# ============================================================

st.subheader("Sensitivity Model Validation")

sensitivity_evaluation = create_evaluation_dataframe(
    sensitivity,
    "cluster_validation"
)

if not sensitivity_evaluation.empty:

    fig_sensitivity_validation = px.line(
        sensitivity_evaluation,
        x="K",
        y="Silhouette_Score",
        markers=True,
        title="Sensitivity Analysis: Silhouette Score Across K"
    )

    fig_sensitivity_validation.add_vline(
        x=sensitivity_clusters,
        line_dash="dash",
        annotation_text="Selected K"
    )

    st.plotly_chart(
        fig_sensitivity_validation,
        width="stretch"
    )


# ============================================================
# ADJUSTED RAND INDEX INTERPRETATION
# ============================================================

st.subheader("Cluster Stability")

st.write(
    f"""
    The Adjusted Rand Index between the original behavioral clustering
    and the sensitivity clustering is **{ari:.4f}**.
    """
)

st.markdown(
    """
    ARI measures agreement between two sets of cluster assignments.
    A value near 1 indicates strong agreement, while a value near 0
    indicates agreement similar to random assignment.

    The observed value suggests that removing the sales-per-size
    feature changes some store memberships.
    """
)


# ============================================================
# BUSINESS INTERPRETATION
# ============================================================

st.divider()

st.header("4. Business Interpretation")

st.subheader("Structural Segmentation")

st.markdown(
    """
    - Structural clusters differentiate stores by scale,
      physical size, sales variability, and store type.
    - Structural segmentation is useful for understanding
      differences in store operating scale.
    - The clusters largely reflect the original store-type
      categories, so they should not be interpreted as wholly
      independent business personas.
    """
)


st.subheader("Behavioral Segmentation")

st.markdown(
    """
    - Behavioral Cluster 0 contains 7 stores.
    - Behavioral Cluster 1 contains 38 stores.
    - Cluster 0 has higher average weekly sales per unit of store size
      and lower sales variability.
    - Cluster 1 has stronger observed holiday uplift and higher
      average weekly sales.
    - These are descriptive characteristics, not proof of
      profitability or operational efficiency.
    """
)


st.subheader("Sensitivity Analysis")

st.markdown(
    """
    - Removing sales per size produces a four-cluster solution.
    - The new solution has a silhouette score of 0.3777.
    - The smallest cluster contains only 2 stores.
    - The ARI of 0.5016 indicates meaningful changes in cluster
      membership compared with the original behavioral model.
    - The four-cluster solution should be treated as a sensitivity
      result rather than automatically replacing the original model.
    """
)


# ============================================================
# LIMITATIONS
# ============================================================

st.divider()

st.header("5. Methodology and Limitations")

with st.expander("Structural Segmentation Limitations"):

    display_limitations(structural)


with st.expander("Behavioral Segmentation Limitations"):

    display_limitations(behavioral)


with st.expander("Sensitivity Analysis Limitations"):

    display_limitations(sensitivity)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Integrated Retail Analytics for Store Optimization | "
    "Store Segmentation | K-Means | PCA | Python | "
    "Pandas | Plotly | Streamlit"
)