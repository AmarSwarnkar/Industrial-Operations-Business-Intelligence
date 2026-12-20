from pathlib import Path

import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Integrated Retail Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.2);
            padding: 16px;
            border-radius: 10px;
        }

        .main-title {
            font-size: 2.3rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .subtitle {
            font-size: 1rem;
            opacity: 0.75;
            margin-bottom: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Retail Analytics")

    st.caption("Integrated Retail Analytics for Store Optimization")

    st.divider()

    st.markdown("### Dashboard Navigation")

    st.info(
        "Use the navigation menu above to explore "
        "the analytical sections."
    )

    st.divider()

    st.markdown("### Project Information")

    st.write("**Analysis Period**")
    st.write("February 2010 – October 2012")

    st.write("**Stores**")
    st.write("45")

    st.write("**Departments**")
    st.write("81")

    st.write("**Forecasting Model**")
    st.write("Tuned XGBoost Regressor")

    st.divider()

    st.caption("Developed using Python and Streamlit.")


# ============================================================
# 4. MAIN PAGE
# ============================================================

st.markdown(
    '<div class="main-title">Integrated Retail Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An interactive analytical platform for retail sales, '
    'forecasting, anomaly detection and store optimization.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 5. PROJECT OVERVIEW
# ============================================================

st.header("Project Overview")

st.write(
    """
    This dashboard transforms historical retail sales data into
    actionable business insights.

    It combines exploratory data analysis, statistical hypothesis
    testing, machine learning, time-series forecasting, anomaly
    detection and store segmentation.
    """
)


# ============================================================
# 6. KEY PERFORMANCE INDICATORS
# ============================================================

st.subheader("Dataset at a Glance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Sales Observations",
        value="421,570"
    )

with col2:
    st.metric(
        label="Stores",
        value="45"
    )

with col3:
    st.metric(
        label="Departments",
        value="81"
    )

with col4:
    st.metric(
        label="Analysis Period",
        value="143 Weeks"
    )


# ============================================================
# 7. MODEL PERFORMANCE
# ============================================================

st.divider()

st.header("Forecasting Model Performance")

st.caption(
    "Final test-set performance of the tuned XGBoost model."
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Mean Absolute Error",
        value="1,211.13"
    )

with col2:
    st.metric(
        label="Root Mean Squared Error",
        value="2,555.43"
    )

with col3:
    st.metric(
        label="R² Score",
        value="0.9866"
    )

with col4:
    st.metric(
        label="Weighted Absolute Percentage Error",
        value="7.54%"
    )


# ============================================================
# 8. BUSINESS INSIGHTS
# ============================================================

st.divider()

st.header("Key Analytical Findings")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Holiday Performance")

    st.metric(
        label="Observed Holiday Sales Uplift",
        value="+7.13%"
    )

    st.write(
        """
        Average weekly sales observations during holiday weeks
        were approximately 7.13% higher than during non-holiday
        weeks. This is an observed association, not proof of
        a causal holiday effect.
        """
    )

with col2:

    st.subheader("Anomaly Detection")

    st.metric(
        label="Combined Anomalies Detected",
        value="21,602"
    )

    st.write(
        """
        The combined IQR and Isolation Forest methods identified
        unusual sales observations for further investigation.
        These detections are not confirmed errors.
        """
    )


# ============================================================
# 9. STORE SEGMENTATION
# ============================================================

st.divider()

st.header("Store Segmentation")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Structural Segmentation")

    st.metric(
        label="Structural Clusters",
        value="4"
    )

    st.write(
        """
        Stores were grouped using structural characteristics,
        including store type, size and sales-related features.
        """
    )

with col2:

    st.subheader("Behavioral Segmentation")

    st.metric(
        label="Behavioral Clusters",
        value="2"
    )

    st.write(
        """
        Stores were grouped using sales efficiency, sales
        variability, holiday response and historical trends.
        """
    )


# ============================================================
# 10. NAVIGATION INSTRUCTIONS
# ============================================================

st.divider()

st.header("Explore the Dashboard")

st.write(
    """
    Use the navigation menu in the sidebar to explore the
    following analytical sections:

    1. Executive Overview
    2. Forecasting Analysis
    3. Anomaly Detection
    4. Store Segmentation

    Each section provides interactive visualizations and
    analytical insights to support retail performance evaluation.
    """
)

# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.caption(
    "Integrated Retail Analytics for Store Optimization | "
    "Historical dataset: 2010–2012 | "
    "Python • Pandas • Scikit-learn • XGBoost • Plotly • Streamlit"
)
