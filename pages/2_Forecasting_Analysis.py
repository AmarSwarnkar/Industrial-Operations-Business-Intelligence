import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    get_forecasting_report,
    get_test_predictions
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Forecasting Analysis",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Demand Forecasting Analysis")

st.markdown(
    """
    Detailed evaluation of the selected XGBoost forecasting model,
    including test-set performance, prediction accuracy, forecast
    errors, and department-level analysis.
    """
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_forecasting_data():

    report = get_forecasting_report()
    predictions = get_test_predictions()

    return report, predictions


try:
    report, predictions = load_forecasting_data()

except Exception as e:
    st.error(f"Unable to load forecasting data: {e}")
    st.stop()


if report is None or predictions is None:
    st.error("Forecasting report or prediction dataset is unavailable.")
    st.stop()


required_columns = {
    "Date",
    "Store",
    "Dept",
    "Actual_Weekly_Sales",
    "Predicted_Weekly_Sales",
    "Forecast_Error",
    "Absolute_Error"
}

missing_columns = required_columns - set(predictions.columns)

if missing_columns:
    st.error(f"Missing prediction columns: {missing_columns}")
    st.stop()


predictions = predictions.copy()
predictions["Date"] = pd.to_datetime(predictions["Date"])


# --------------------------------------------------
# FORECASTING METRICS
# --------------------------------------------------

metrics = report["evaluation_metrics"]
baseline = report["baseline_test_metrics"]

mae = metrics["MAE"]
rmse = metrics["RMSE"]
r2 = metrics["R2"]
wape = metrics["WAPE_Percent"]
bias = metrics["Mean_Forecast_Bias"]

baseline_mae = baseline["MAE"]
baseline_wape = baseline["WAPE_Percent"]

mae_improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

wape_improvement = (
    (baseline_wape - wape) / baseline_wape
) * 100


# --------------------------------------------------
# MODEL PERFORMANCE SNAPSHOT
# --------------------------------------------------

st.header("Model Performance Snapshot")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Test MAE",
    f"{mae:,.2f}"
)

col2.metric(
    "Test RMSE",
    f"{rmse:,.2f}"
)

col3.metric(
    "Test R²",
    f"{r2:.4f}"
)

col4.metric(
    "Test WAPE",
    f"{wape:.2f}%"
)

col5, col6, col7 = st.columns(3)

col5.metric(
    "MAE Improvement",
    f"{mae_improvement:.2f}%"
)

col6.metric(
    "WAPE Improvement",
    f"{wape_improvement:.2f}%"
)

col7.metric(
    "Mean Forecast Bias",
    f"{bias:,.2f}"
)

st.caption(
    "All metrics are calculated on the chronological test partition. "
    "Sales values are expressed in the original dataset units."
)


# --------------------------------------------------
# FILTERS
# --------------------------------------------------

st.divider()
st.header("Forecast Analysis Filters")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    available_stores = sorted(
        predictions["Store"].dropna().unique().tolist()
    )

    selected_stores = st.multiselect(
        "Select Stores",
        options=available_stores,
        default=available_stores
    )

with filter_col2:
    available_departments = sorted(
        predictions["Dept"].dropna().unique().tolist()
    )

    selected_departments = st.multiselect(
        "Select Departments",
        options=available_departments,
        default=available_departments
    )

with filter_col3:
    min_date = predictions["Date"].min().date()
    max_date = predictions["Date"].max().date()

    selected_dates = st.date_input(
        "Select Forecast Period",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )


if not selected_stores or not selected_departments:
    st.warning("Select at least one store and one department.")
    st.stop()

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    st.warning("Please select a valid start and end date.")
    st.stop()

start_date = pd.Timestamp(selected_dates[0])
end_date = pd.Timestamp(selected_dates[1])

if start_date > end_date:
    st.warning("Start date cannot be later than end date.")
    st.stop()


filtered = predictions[
    predictions["Store"].isin(selected_stores)
    & predictions["Dept"].isin(selected_departments)
    & predictions["Date"].between(start_date, end_date)
].copy()


if filtered.empty:
    st.warning("No forecasting records match the selected filters.")
    st.stop()


# --------------------------------------------------
# FILTERED PERFORMANCE
# --------------------------------------------------

st.divider()
st.header("Filtered Forecast Performance")

filtered_actual = filtered["Actual_Weekly_Sales"]
filtered_predicted = filtered["Predicted_Weekly_Sales"]
filtered_error = filtered["Forecast_Error"]

filtered_mae = filtered["Absolute_Error"].mean()

filtered_rmse = np.sqrt(
    np.mean(filtered_error ** 2)
)

denominator = filtered_actual.abs().sum()

filtered_wape = (
    filtered["Absolute_Error"].sum() / denominator * 100
    if denominator != 0 else np.nan
)

filtered_bias = filtered_error.mean()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Filtered Observations", f"{len(filtered):,}")
c2.metric("Filtered MAE", f"{filtered_mae:,.2f}")
c3.metric(
    "Filtered RMSE",
    f"{filtered_rmse:,.2f}"
)
c4.metric(
    "Filtered WAPE",
    f"{filtered_wape:.2f}%" if pd.notna(filtered_wape) else "N/A"
)

st.caption(
    "Filtered metrics are recalculated from the selected prediction records. "
    "WAPE uses the sum of absolute actual sales as its denominator."
)


# --------------------------------------------------
# ACTUAL VS PREDICTED SALES
# --------------------------------------------------

st.divider()
st.header("Actual vs Predicted Weekly Sales")

weekly_comparison = (
    filtered.groupby("Date", as_index=False)
    .agg(
        Actual_Sales=("Actual_Weekly_Sales", "sum"),
        Predicted_Sales=("Predicted_Weekly_Sales", "sum")
    )
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=weekly_comparison["Date"],
        y=weekly_comparison["Actual_Sales"],
        mode="lines",
        name="Actual Sales"
    )
)

fig.add_trace(
    go.Scatter(
        x=weekly_comparison["Date"],
        y=weekly_comparison["Predicted_Sales"],
        mode="lines",
        name="Predicted Sales"
    )
)

fig.update_layout(
    title="Weekly Actual Sales vs Forecasted Sales",
    xaxis_title="Date",
    yaxis_title="Sales (Original Dataset Units)",
    hovermode="x unified",
    legend_title="Series"
)

st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# FORECAST ERROR DISTRIBUTION
# --------------------------------------------------

st.divider()
st.header("Forecast Error Analysis")

error_col1, error_col2 = st.columns(2)

with error_col1:

    fig_error = px.histogram(
        filtered,
        x="Forecast_Error",
        nbins=60,
        title="Distribution of Forecast Errors",
        labels={
            "Forecast_Error": "Forecast Error"
        }
    )

    fig_error.add_vline(
        x=0,
        line_dash="dash",
        annotation_text="Zero Error"
    )

    st.plotly_chart(fig_error, width="stretch")


with error_col2:

    fig_absolute = px.box(
        filtered,
        y="Absolute_Error",
        title="Distribution of Absolute Forecast Errors",
        labels={
            "Absolute_Error": "Absolute Error"
        }
    )

    st.plotly_chart(fig_absolute, width="stretch")


# --------------------------------------------------
# ACTUAL VS PREDICTED SCATTER
# --------------------------------------------------

st.divider()
st.header("Prediction Accuracy")

scatter_data = filtered

if len(scatter_data) > 15000:
    scatter_data = scatter_data.sample(
        n=15000,
        random_state=42
    )

fig_scatter = px.scatter(
    scatter_data,
    x="Actual_Weekly_Sales",
    y="Predicted_Weekly_Sales",
    color="Forecast_Error",
    opacity=0.55,
    title="Actual Sales vs Predicted Sales",
    labels={
        "Actual_Weekly_Sales": "Actual Sales",
        "Predicted_Weekly_Sales": "Predicted Sales",
        "Forecast_Error": "Forecast Error"
    },
    color_continuous_midpoint=0
)

minimum_value = min(
    scatter_data["Actual_Weekly_Sales"].min(),
    scatter_data["Predicted_Weekly_Sales"].min()
)

maximum_value = max(
    scatter_data["Actual_Weekly_Sales"].max(),
    scatter_data["Predicted_Weekly_Sales"].max()
)

fig_scatter.add_trace(
    go.Scatter(
        x=[minimum_value, maximum_value],
        y=[minimum_value, maximum_value],
        mode="lines",
        name="Perfect Prediction",
        line=dict(dash="dash")
    )
)

st.plotly_chart(fig_scatter, width="stretch")


# --------------------------------------------------
# DEPARTMENT-LEVEL FORECAST PERFORMANCE
# --------------------------------------------------

st.divider()
st.header("Department-Level Forecast Performance")

department_performance = (
    filtered.groupby("Dept")
    .agg(
        Observations=("Absolute_Error", "count"),
        Actual_Sales=("Actual_Weekly_Sales", "sum"),
        Predicted_Sales=("Predicted_Weekly_Sales", "sum"),
        Total_Absolute_Error=("Absolute_Error", "sum"),
        Mean_Absolute_Error=("Absolute_Error", "mean")
    )
    .reset_index()
)

department_performance["WAPE_Percent"] = np.where(
    department_performance["Actual_Sales"].abs() > 0,
    department_performance["Total_Absolute_Error"]
    / department_performance["Actual_Sales"].abs() * 100,
    np.nan
)

department_performance = department_performance.sort_values(
    "WAPE_Percent",
    ascending=False
)

fig_department = px.bar(
    department_performance,
    x="Dept",
    y="WAPE_Percent",
    title="Department-Level WAPE",
    labels={
        "Dept": "Department",
        "WAPE_Percent": "WAPE (%)"
    },
    hover_data=[
        "Observations",
        "Actual_Sales",
        "Mean_Absolute_Error"
    ]
)

st.plotly_chart(fig_department, width="stretch")

st.dataframe(
    department_performance,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# STORE-LEVEL FORECAST PERFORMANCE
# --------------------------------------------------

st.divider()
st.header("Store-Level Forecast Performance")

store_performance = (
    filtered.groupby("Store")
    .agg(
        Observations=("Absolute_Error", "count"),
        Actual_Sales=("Actual_Weekly_Sales", "sum"),
        Total_Absolute_Error=("Absolute_Error", "sum"),
        Mean_Absolute_Error=("Absolute_Error", "mean")
    )
    .reset_index()
)

store_performance["WAPE_Percent"] = np.where(
    store_performance["Actual_Sales"].abs() > 0,
    store_performance["Total_Absolute_Error"]
    / store_performance["Actual_Sales"].abs() * 100,
    np.nan
)

store_performance = store_performance.sort_values(
    "WAPE_Percent",
    ascending=False
)

fig_store = px.bar(
    store_performance,
    x="Store",
    y="WAPE_Percent",
    title="Store-Level WAPE",
    labels={
        "Store": "Store",
        "WAPE_Percent": "WAPE (%)"
    }
)

st.plotly_chart(fig_store, width="stretch")

st.dataframe(
    store_performance,
    width="stretch",
    hide_index=True
)


# --------------------------------------------------
# METHODOLOGY AND LIMITATIONS
# --------------------------------------------------

st.divider()

st.header("Forecasting Methodology and Limitations")

with st.expander("Forecasting Protocol"):

    protocol = report.get(
        "forecasting_protocol",
        "Forecasting protocol information unavailable."
    )

    if isinstance(protocol, (dict, list)):
        st.json(protocol)
    else:
        st.info(str(protocol))

    st.markdown(
        """
        **Forecasting approach:** One-week-ahead rolling forecasting.

        The actual sales from the preceding week are assumed available
        when generating the next week's prediction.

        This evaluation does not represent a fixed-origin,
        multi-week forecast.
        """
    )


with st.expander("Baseline Comparison"):

    comparison = report.get(
        "baseline_comparison",
        {}
    )

    st.json(comparison)

    st.markdown(
        f"""
        The tuned XGBoost model achieved a **{mae_improvement:.2f}%**
        reduction in MAE and a **{wape_improvement:.2f}%**
        reduction in WAPE compared with the naive baseline on the
        test partition.

        **Methodological disclosure:** The naive baseline was
        evaluated on the test partition during an earlier development
        phase. The test partition was not used to tune or select
        the XGBoost model.
        """
    )


with st.expander("Interpretation and Limitations"):

    st.markdown(
        """
        - Forecast accuracy is evaluated on a chronological test partition.
        - Historical weekly sales are important predictive features.
        - Actual preceding-week sales are assumed available.
        - The model does not establish causal relationships.
        - Results may change under different economic and operational conditions.
        - WAPE is used because the dataset contains negative sales observations.
        - Forecast accuracy does not automatically translate into
          inventory optimization or higher profitability.
        - The dataset does not provide sufficient inventory, stockout,
          margin, or supplier lead-time information.
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Integrated Retail Analytics for Store Optimization | "
    "Forecasting Analysis | XGBoost | Python | Pandas | Plotly | Streamlit"
)