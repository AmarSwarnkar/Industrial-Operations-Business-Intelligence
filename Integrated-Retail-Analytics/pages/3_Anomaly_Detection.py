import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import get_anomaly_data


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Anomaly Detection",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Retail Sales Anomaly Detection")

st.markdown(
    """
    Monitor unusual retail sales observations using two complementary
    techniques: the Interquartile Range (IQR) method and Isolation Forest.
    """
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_anomaly_data():
    return get_anomaly_data()


try:
    anomaly_data = load_anomaly_data()

except Exception as e:
    st.error(f"Unable to load anomaly dataset: {e}")
    st.stop()


if anomaly_data is None or anomaly_data.empty:
    st.error("Anomaly dataset is unavailable or empty.")
    st.stop()


df = anomaly_data.copy()

required_columns = {
    "Store",
    "Dept",
    "Date",
    "Weekly_Sales",
    "IQR_Anomaly",
    "IF_Anomaly"
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df["IQR_Anomaly"] = (
    df["IQR_Anomaly"].fillna(False).astype(bool)
)

df["IF_Anomaly"] = (
    df["IF_Anomaly"].fillna(False).astype(bool)
)

df["Combined_Anomaly"] = (
    df["IQR_Anomaly"] | df["IF_Anomaly"]
)

df["Anomaly_Category"] = np.select(
    [
        df["IQR_Anomaly"] & df["IF_Anomaly"],
        df["IQR_Anomaly"] & ~df["IF_Anomaly"],
        ~df["IQR_Anomaly"] & df["IF_Anomaly"]
    ],
    [
        "Detected by Both",
        "IQR Only",
        "Isolation Forest Only"
    ],
    default="Normal"
)


# --------------------------------------------------
# OVERALL ANOMALY METRICS
# --------------------------------------------------

total_observations = len(df)

iqr_count = int(df["IQR_Anomaly"].sum())
if_count = int(df["IF_Anomaly"].sum())

combined_count = int(df["Combined_Anomaly"].sum())

both_count = int(
    (df["IQR_Anomaly"] & df["IF_Anomaly"]).sum()
)

iqr_only_count = int(
    (df["IQR_Anomaly"] & ~df["IF_Anomaly"]).sum()
)

if_only_count = int(
    (~df["IQR_Anomaly"] & df["IF_Anomaly"]).sum()
)

normal_count = total_observations - combined_count

combined_percentage = (
    combined_count / total_observations * 100
    if total_observations else 0
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

st.header("Anomaly Detection Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Observations",
    f"{total_observations:,}"
)

c2.metric(
    "IQR Anomalies",
    f"{iqr_count:,}"
)

c3.metric(
    "Isolation Forest Anomalies",
    f"{if_count:,}"
)

c4.metric(
    "Combined Unique Anomalies",
    f"{combined_count:,}"
)

st.info(
    f"{combined_percentage:.2f}% of observations were flagged "
    "by at least one detection method."
)


# --------------------------------------------------
# FILTERS
# --------------------------------------------------

st.divider()
st.header("Anomaly Analysis Filters")

col1, col2, col3 = st.columns(3)

with col1:

    available_stores = sorted(
        df["Store"].dropna().unique().tolist()
    )

    selected_stores = st.multiselect(
        "Select Stores",
        options=available_stores,
        default=available_stores,
        key="anomaly_stores"
    )

with col2:

    available_departments = sorted(
        df["Dept"].dropna().unique().tolist()
    )

    selected_departments = st.multiselect(
        "Select Departments",
        options=available_departments,
        default=available_departments,
        key="anomaly_departments"
    )

with col3:

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    selected_dates = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="anomaly_dates"
    )


if not selected_stores or not selected_departments:
    st.warning("Select at least one store and one department.")
    st.stop()

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    st.warning("Please select a valid date range.")
    st.stop()

start_date = pd.Timestamp(selected_dates[0])
end_date = pd.Timestamp(selected_dates[1])

if start_date > end_date:
    st.warning("Start date cannot be later than end date.")
    st.stop()


filtered = df[
    df["Store"].isin(selected_stores)
    & df["Dept"].isin(selected_departments)
    & df["Date"].between(start_date, end_date)
].copy()


if filtered.empty:
    st.warning("No observations match the selected filters.")
    st.stop()


# --------------------------------------------------
# FILTERED METRICS
# --------------------------------------------------

st.divider()
st.header("Filtered Anomaly Statistics")

filtered_total = len(filtered)

filtered_iqr = int(filtered["IQR_Anomaly"].sum())
filtered_if = int(filtered["IF_Anomaly"].sum())

filtered_combined = int(
    filtered["Combined_Anomaly"].sum()
)

filtered_both = int(
    (
        filtered["IQR_Anomaly"]
        & filtered["IF_Anomaly"]
    ).sum()
)

filtered_percentage = (
    filtered_combined / filtered_total * 100
    if filtered_total else 0
)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Observations", f"{filtered_total:,}")
m2.metric("IQR Flags", f"{filtered_iqr:,}")
m3.metric("Isolation Forest Flags", f"{filtered_if:,}")
m4.metric("Combined Flags", f"{filtered_combined:,}")

st.caption(
    f"Combined anomaly rate in the filtered dataset: "
    f"{filtered_percentage:.2f}%"
)


# --------------------------------------------------
# METHOD COMPARISON
# --------------------------------------------------

st.divider()
st.header("Comparison of Detection Methods")

method_comparison = pd.DataFrame(
    {
        "Detection Method": [
            "IQR",
            "Isolation Forest"
        ],
        "Anomaly Count": [
            filtered_iqr,
            filtered_if
        ]
    }
)

fig_methods = px.bar(
    method_comparison,
    x="Detection Method",
    y="Anomaly Count",
    color="Detection Method",
    title="Anomalies Identified by Each Method",
    text="Anomaly Count"
)

fig_methods.update_traces(
    textposition="outside"
)

st.plotly_chart(
    fig_methods,
    width="stretch"
)


# --------------------------------------------------
# OVERLAP ANALYSIS
# --------------------------------------------------

st.divider()
st.header("Detection Method Overlap")

overlap = pd.DataFrame(
    {
        "Category": [
            "Detected by Both",
            "IQR Only",
            "Isolation Forest Only",
            "Normal"
        ],
        "Observations": [
            filtered_both,
            filtered_iqr - filtered_both,
            filtered_if - filtered_both,
            filtered_total - filtered_combined
        ]
    }
)

fig_overlap = px.pie(
    overlap,
    names="Category",
    values="Observations",
    title="Distribution of Anomaly Detection Results",
    hole=0.45
)

st.plotly_chart(
    fig_overlap,
    width="stretch"
)

st.dataframe(
    overlap,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# SALES TREND WITH ANOMALIES
# --------------------------------------------------

st.divider()
st.header("Sales Trend and Detected Anomalies")

trend_data = filtered.sort_values("Date")

fig_trend = go.Figure()

fig_trend.add_trace(
    go.Scatter(
        x=trend_data["Date"],
        y=trend_data["Weekly_Sales"],
        mode="lines",
        name="Weekly Sales",
        opacity=0.65
    )
)

anomaly_points = trend_data[
    trend_data["Combined_Anomaly"]
]

fig_trend.add_trace(
    go.Scatter(
        x=anomaly_points["Date"],
        y=anomaly_points["Weekly_Sales"],
        mode="markers",
        name="Detected Anomalies",
        marker=dict(
            size=7,
            symbol="x"
        )
    )
)

fig_trend.update_layout(
    title="Weekly Sales with Anomaly Flags",
    xaxis_title="Date",
    yaxis_title="Weekly Sales (Original Dataset Units)",
    hovermode="x unified"
)

st.plotly_chart(
    fig_trend,
    width="stretch"
)


# --------------------------------------------------
# ANOMALY CATEGORY DISTRIBUTION
# --------------------------------------------------

st.divider()
st.header("Anomaly Category Distribution")

category_counts = (
    filtered["Anomaly_Category"]
    .value_counts()
    .rename_axis("Category")
    .reset_index(name="Observations")
)

fig_category = px.bar(
    category_counts,
    x="Category",
    y="Observations",
    color="Category",
    title="Normal and Anomalous Observations",
    text="Observations"
)

fig_category.update_traces(
    textposition="outside"
)

st.plotly_chart(
    fig_category,
    width="stretch"
)


# --------------------------------------------------
# STORE-LEVEL ANOMALY ANALYSIS
# --------------------------------------------------

st.divider()
st.header("Store-Level Anomaly Analysis")

store_anomalies = (
    filtered.groupby("Store")
    .agg(
        Total_Observations=("Combined_Anomaly", "size"),
        Anomaly_Count=("Combined_Anomaly", "sum")
    )
    .reset_index()
)

store_anomalies["Anomaly_Rate_Percent"] = (
    store_anomalies["Anomaly_Count"]
    / store_anomalies["Total_Observations"]
    * 100
)

store_anomalies = store_anomalies.sort_values(
    "Anomaly_Rate_Percent",
    ascending=False
)

fig_store = px.bar(
    store_anomalies,
    x="Store",
    y="Anomaly_Rate_Percent",
    title="Anomaly Rate by Store",
    labels={
        "Anomaly_Rate_Percent": "Anomaly Rate (%)"
    },
    hover_data=[
        "Total_Observations",
        "Anomaly_Count"
    ]
)

st.plotly_chart(
    fig_store,
    width="stretch"
)

st.dataframe(
    store_anomalies,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# DEPARTMENT-LEVEL ANOMALY ANALYSIS
# --------------------------------------------------

st.divider()
st.header("Department-Level Anomaly Analysis")

department_anomalies = (
    filtered.groupby("Dept")
    .agg(
        Total_Observations=("Combined_Anomaly", "size"),
        Anomaly_Count=("Combined_Anomaly", "sum")
    )
    .reset_index()
)

department_anomalies["Anomaly_Rate_Percent"] = (
    department_anomalies["Anomaly_Count"]
    / department_anomalies["Total_Observations"]
    * 100
)

department_anomalies = department_anomalies.sort_values(
    "Anomaly_Rate_Percent",
    ascending=False
)

fig_dept = px.bar(
    department_anomalies,
    x="Dept",
    y="Anomaly_Rate_Percent",
    title="Anomaly Rate by Department",
    labels={
        "Anomaly_Rate_Percent": "Anomaly Rate (%)"
    }
)

st.plotly_chart(
    fig_dept,
    width="stretch"
)

st.dataframe(
    department_anomalies,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# ANOMALOUS OBSERVATIONS TABLE
# --------------------------------------------------

st.divider()
st.header("Detected Anomalous Observations")

anomalous_records = filtered[
    filtered["Combined_Anomaly"]
].copy()

display_columns = [
    "Date",
    "Store",
    "Dept",
    "Weekly_Sales",
    "IQR_Anomaly",
    "IF_Anomaly",
    "Anomaly_Category"
]

# Include available anomaly scores when present.
score_columns = [
    column
    for column in df.columns
    if "score" in column.lower()
    and column not in display_columns
]

display_columns.extend(score_columns)

display_columns = [
    column
    for column in display_columns
    if column in anomalous_records.columns
]

anomalous_records = anomalous_records.sort_values(
    "Date",
    ascending=False
)

st.dataframe(
    anomalous_records[display_columns],
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# DOWNLOAD RESULTS
# --------------------------------------------------

st.subheader("Export Anomaly Results")

csv_data = anomalous_records.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Anomalies (CSV)",
    data=csv_data,
    file_name="filtered_retail_anomalies.csv",
    mime="text/csv"
)


# --------------------------------------------------
# METHODOLOGY AND LIMITATIONS
# --------------------------------------------------

st.divider()
st.header("Methodology and Limitations")

with st.expander("How the Methods Work"):

    st.markdown(
        """
        **1. Interquartile Range (IQR)**

        The IQR method identifies observations outside statistical
        bounds based on the first and third quartiles.

        **2. Isolation Forest**

        Isolation Forest identifies observations that are relatively
        easy to isolate in the feature space.

        **3. Combined Detection**

        An observation is classified as anomalous if either method
        flags it. The combined result is the union of both methods.
        """
    )


with st.expander("Important Analytical Limitations"):

    st.markdown(
        """
        - An anomaly is not automatically a data error.
        - An anomaly is not evidence of fraud.
        - IQR detection does not explicitly account for all seasonal
          and trend effects.
        - Isolation Forest uses a selected contamination parameter;
          its anomaly rate is not an independently measured real-world
          anomaly prevalence.
        - The dataset does not contain verified anomaly labels.
        - Therefore, precision, recall, and classification accuracy
          cannot be established.
        - Unusual sales observations should be investigated using
          business context before operational decisions are made.
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Integrated Retail Analytics for Store Optimization | "
    "Anomaly Detection | IQR | Isolation Forest | "
    "Python | Pandas | Plotly | Streamlit"
)