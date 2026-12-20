import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    get_integrated_data,
    get_forecasting_report,
    get_test_predictions,
    get_anomaly_data,
    get_structural_segmentation_report,
    get_behavioral_segmentation_report,
    get_business_recommendations,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Executive Overview | Retail Analytics",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            padding: 15px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD PROJECT DATA
# ============================================================

@st.cache_data
def load_dashboard_data():

    return {
        "sales": get_integrated_data(),
        "forecast_report": get_forecasting_report(),
        "predictions": get_test_predictions(),
        "anomalies": get_anomaly_data(),
        "structural": get_structural_segmentation_report(),
        "behavioral": get_behavioral_segmentation_report(),
        "recommendations": get_business_recommendations(),
    }


st.title("📊 Executive Overview")

st.markdown(
    """
    ### Integrated Retail Analytics for Store Optimization

    An integrated analytical view of retail sales performance,
    demand forecasting, anomaly detection, store segmentation,
    and business recommendations.
    """
)

try:
    data = load_dashboard_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


sales = data["sales"]
forecast_report = data["forecast_report"]
predictions = data["predictions"]
anomalies = data["anomalies"]
structural = data["structural"]
behavioral = data["behavioral"]
recommendations = data["recommendations"]


# ============================================================
# DATA PREPARATION
# ============================================================

sales["Date"] = pd.to_datetime(sales["Date"])

total_observations = len(sales)
total_stores = sales["Store"].nunique()
total_departments = sales["Dept"].nunique()

date_start = sales["Date"].min()
date_end = sales["Date"].max()

total_sales = sales["Weekly_Sales"].sum()
average_sales = sales["Weekly_Sales"].mean()

holiday_sales = sales.loc[
    sales["IsHoliday"], "Weekly_Sales"
].mean()

nonholiday_sales = sales.loc[
    ~sales["IsHoliday"], "Weekly_Sales"
].mean()

holiday_uplift = (
    (holiday_sales / nonholiday_sales) - 1
) * 100 if nonholiday_sales != 0 else 0


# Forecast metrics
metrics = forecast_report["evaluation_metrics"]
baseline_metrics = forecast_report["baseline_test_metrics"]
comparison = forecast_report["baseline_comparison"]

mae = metrics["MAE"]
rmse = metrics["RMSE"]
r2 = metrics["R2"]
wape = metrics["WAPE_Percent"]

baseline_mae = baseline_metrics["MAE"]
baseline_wape = baseline_metrics["WAPE_Percent"]

mae_improvement = comparison["MAE_Improvement_Percent"]


# Anomaly metrics
total_anomaly_observations = len(anomalies)

iqr_anomalies = int(anomalies["IQR_Anomaly"].sum())
if_anomalies = int(anomalies["IF_Anomaly"].sum())

combined_anomalies = int(
    (
        anomalies["IQR_Anomaly"]
        | anomalies["IF_Anomaly"]
    ).sum()
)

anomaly_percentage = (
    combined_anomalies / total_anomaly_observations
) * 100 if total_anomaly_observations else 0


# Segmentation metrics
structural_cluster_count = structural[
    "selected_number_of_clusters"
]

behavioral_cluster_count = behavioral[
    "selected_number_of_clusters"
]

# Business recommendations
recommendation_list = recommendations.get(
    "recommendations", []
)

high_priority_count = sum(
    item.get("Priority") == "High"
    for item in recommendation_list
)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Dashboard Filters")

available_stores = sorted(sales["Store"].unique())

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    options=available_stores,
    default=available_stores
)

filtered_sales = sales[
    sales["Store"].isin(selected_stores)
].copy()

if filtered_sales.empty:
    st.warning("No data available for the selected stores.")
    st.stop()


# ============================================================
# SECTION 1: BUSINESS KPIs
# ============================================================

st.subheader("Business Performance Snapshot")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Sales Observations", f"{total_observations:,}")
col2.metric("Total Stores", f"{total_stores:,}")
col3.metric("Departments", f"{total_departments:,}")
col4.metric("Average Sales / Observation", f"{average_sales:,.2f}")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Observed Sales", f"{total_sales:,.2f}")
col2.metric("Holiday Sales Uplift", f"{holiday_uplift:+.2f}%")
col3.metric(
    "Combined Anomalies",
    f"{combined_anomalies:,}",
    f"{anomaly_percentage:.2f}% of observations"
)
col4.metric(
    "Forecast WAPE",
    f"{wape:.2f}%",
    f"{mae_improvement:.2f}% MAE improvement vs baseline"
)

st.caption(
    f"Observation period: {date_start:%d %b %Y} "
    f"to {date_end:%d %b %Y}. "
    "Sales values are displayed in the dataset's original units; "
    "the dataset does not explicitly establish a currency."
)


# ============================================================
# SECTION 2: SALES PERFORMANCE
# ============================================================

st.divider()
st.subheader("Sales Performance Analysis")

col1, col2 = st.columns(2)

with col1:

    weekly_sales = (
        filtered_sales
        .groupby("Date", as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values("Date")
    )

    fig_sales = px.line(
        weekly_sales,
        x="Date",
        y="Weekly_Sales",
        title="Weekly Sales Trend",
        labels={
            "Date": "Date",
            "Weekly_Sales": "Weekly Sales"
        }
    )

    fig_sales.update_layout(
        hovermode="x unified",
        height=400
    )

    st.plotly_chart(fig_sales, width="stretch")


with col2:

    holiday_comparison = (
        filtered_sales
        .groupby("IsHoliday", as_index=False)["Weekly_Sales"]
        .mean()
    )

    holiday_comparison["Period"] = holiday_comparison[
        "IsHoliday"
    ].map({
        True: "Holiday",
        False: "Non-Holiday"
    })

    fig_holiday = px.bar(
        holiday_comparison,
        x="Period",
        y="Weekly_Sales",
        color="Period",
        title="Average Sales: Holiday vs Non-Holiday",
        labels={"Weekly_Sales": "Average Weekly Sales"},
        text_auto=".2s"
    )

    fig_holiday.update_layout(
        showlegend=False,
        height=400
    )

    st.plotly_chart(fig_holiday, width="stretch")

st.caption(
    "Holiday uplift is an observational difference, not proof "
    "that holidays caused the increase in sales."
)


# ============================================================
# SECTION 3: FORECASTING PERFORMANCE
# ============================================================

st.divider()
st.subheader("Demand Forecasting Performance")

st.markdown(
    f"**Selected model:** {forecast_report['model']['algorithm']}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Test MAE", f"{mae:,.2f}")
col2.metric("Test RMSE", f"{rmse:,.2f}")
col3.metric("Test R²", f"{r2:.4f}")
col4.metric("Test WAPE", f"{wape:.2f}%")


forecast_comparison = pd.DataFrame({
    "Model": ["Naive Baseline", "Tuned XGBoost"],
    "MAE": [baseline_mae, mae],
    "WAPE": [baseline_wape, wape]
})

col1, col2 = st.columns(2)

with col1:

    fig_mae = px.bar(
        forecast_comparison,
        x="Model",
        y="MAE",
        color="Model",
        title="Test MAE Comparison",
        text_auto=".2f"
    )

    fig_mae.update_layout(showlegend=False, height=350)

    st.plotly_chart(fig_mae, width="stretch")


with col2:

    fig_wape = px.bar(
        forecast_comparison,
        x="Model",
        y="WAPE",
        color="Model",
        title="Test WAPE Comparison",
        text_auto=".2f"
    )

    fig_wape.update_layout(showlegend=False, height=350)

    st.plotly_chart(fig_wape, width="stretch")


# Actual vs predicted sales
prediction_trend = (
    predictions
    .assign(Date=pd.to_datetime(predictions["Date"]))
    .groupby("Date", as_index=False)[
        ["Actual_Weekly_Sales", "Predicted_Weekly_Sales"]
    ]
    .sum()
    .sort_values("Date")
)

fig_prediction = go.Figure()

fig_prediction.add_trace(
    go.Scatter(
        x=prediction_trend["Date"],
        y=prediction_trend["Actual_Weekly_Sales"],
        mode="lines",
        name="Actual Sales"
    )
)

fig_prediction.add_trace(
    go.Scatter(
        x=prediction_trend["Date"],
        y=prediction_trend["Predicted_Weekly_Sales"],
        mode="lines",
        name="Predicted Sales"
    )
)

fig_prediction.update_layout(
    title="Actual vs Predicted Weekly Sales — Test Period",
    xaxis_title="Date",
    yaxis_title="Weekly Sales",
    hovermode="x unified",
    height=420
)

st.plotly_chart(fig_prediction, width="stretch")

st.info(forecast_report["forecasting_protocol"])

with st.expander("Forecasting Methodology and Limitations"):

    st.write(forecast_report["test_set_methodology_note"])

    st.write(
        f"Test observations: "
        f"{forecast_report['test_dataset']['observations']:,}"
    )

    st.write(
        f"Test dates: "
        f"{forecast_report['test_dataset']['unique_dates']}"
    )

    st.write(
        f"Forecast bias: "
        f"{metrics['Mean_Forecast_Bias']:,.2f}"
    )


# ============================================================
# SECTION 4: ANOMALY DETECTION
# ============================================================

st.divider()
st.subheader("Sales Anomaly Monitoring")

col1, col2, col3 = st.columns(3)

col1.metric("IQR Anomalies", f"{iqr_anomalies:,}")
col2.metric("Isolation Forest Anomalies", f"{if_anomalies:,}")
col3.metric("Combined Unique Anomalies", f"{combined_anomalies:,}")


anomaly_comparison = pd.DataFrame({
    "Detection Method": [
        "IQR",
        "Isolation Forest",
        "Combined Unique"
    ],
    "Observations": [
        iqr_anomalies,
        if_anomalies,
        combined_anomalies
    ]
})

fig_anomaly = px.bar(
    anomaly_comparison,
    x="Detection Method",
    y="Observations",
    color="Detection Method",
    title="Anomaly Detection Comparison",
    text_auto=True
)

fig_anomaly.update_layout(showlegend=False, height=350)

st.plotly_chart(fig_anomaly, width="stretch")

st.caption(
    "Combined anomalies represent the union of IQR and Isolation "
    "Forest flags. Anomaly flags are investigation signals, "
    "not confirmed errors or fraud."
)


# ============================================================
# SECTION 5: STORE SEGMENTATION
# ============================================================

st.divider()
st.subheader("Store Segmentation Overview")

col1, col2 = st.columns(2)

with col1:

    structural_sizes = structural["cluster_sizes"]

    structural_df = pd.DataFrame({
        "Cluster": [
            f"Cluster {key}" for key in structural_sizes.keys()
        ],
        "Stores": list(structural_sizes.values())
    })

    fig_structural = px.bar(
        structural_df,
        x="Cluster",
        y="Stores",
        title="Structural Store Segmentation",
        text_auto=True
    )

    fig_structural.update_layout(height=350)

    st.plotly_chart(fig_structural, width="stretch")

    st.metric("Structural Clusters", structural_cluster_count)

    st.caption(
        f"Silhouette score: "
        f"{structural['selected_model_silhouette_score']:.4f}"
    )


with col2:

    behavioral_sizes = behavioral["cluster_sizes"]

    behavioral_df = pd.DataFrame({
        "Cluster": [
            f"Cluster {key}" for key in behavioral_sizes.keys()
        ],
        "Stores": list(behavioral_sizes.values())
    })

    fig_behavioral = px.bar(
        behavioral_df,
        x="Cluster",
        y="Stores",
        title="Behavioral Store Segmentation",
        text_auto=True
    )

    fig_behavioral.update_layout(height=350)

    st.plotly_chart(fig_behavioral, width="stretch")

    st.metric("Behavioral Clusters", behavioral_cluster_count)

    st.caption(
        f"Silhouette score: "
        f"{behavioral['selected_silhouette_score']:.4f}"
    )


# ============================================================
# SECTION 6: BUSINESS RECOMMENDATIONS
# ============================================================

st.divider()
st.subheader("Business Recommendations")

st.metric(
    "Total Recommendations",
    len(recommendation_list),
    f"{high_priority_count} High Priority"
)

if recommendation_list:

    recommendation_df = pd.DataFrame(recommendation_list)

    priority_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    recommendation_df["_priority_order"] = (
        recommendation_df["Priority"]
        .map(priority_order)
        .fillna(3)
    )

    recommendation_df = (
        recommendation_df
        .sort_values("_priority_order")
        .drop(columns="_priority_order")
    )

    st.dataframe(
        recommendation_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Business_Area": "Business Area",
            "Finding": "Analytical Finding",
            "Recommended_Action": "Recommended Action",
            "Priority": "Priority",
            "Evidence": "Supporting Evidence",
            "Limitation": "Limitation"
        }
    )


# ============================================================
# SECTION 7: PROJECT LIMITATIONS
# ============================================================

st.divider()
st.subheader("Analytical Limitations")

limitations = recommendations.get(
    "methodological_limitations", []
)

if limitations:

    with st.expander("View Methodological Limitations"):

        for index, limitation in enumerate(limitations, start=1):
            st.markdown(f"{index}. {limitation}")

st.warning(
    """
    **Business interpretation:** This project analyzes historical
    sales patterns and generates analytical recommendations.
    It does not directly optimize inventory or calculate
    profitability because inventory levels, stockouts, purchase
    costs, supplier lead times, and product margins are not
    available in the supplied dataset.
    """
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Integrated Retail Analytics for Store Optimization | "
    "Executive Overview | Built with Python, Pandas, "
    "Plotly and Streamlit"
)