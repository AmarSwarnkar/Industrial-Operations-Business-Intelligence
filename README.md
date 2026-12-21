# Integrated Retail Analytics for Store Optimization

<p align="center">
  <strong>An end-to-end retail analytics and business intelligence application</strong><br/>
  Turning historical retail data into forecasts, anomaly insights, store segments, and actionable business recommendations.
</p>

<p align="center">
  <a href="https://industrial-operations-business-intelligence-rikd7jy28iggwpxj5z.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Dashboard-Open%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open live Streamlit dashboard"></a>
  <a href="https://github.com/AmarSwarnkar/Industrial-Operations-Business-Intelligence"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub repository"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit deployed">
</p>

> **Live deployment:** The dashboard has been deployed on Streamlit Community Cloud. Open the [live application](https://industrial-operations-business-intelligence-rikd7jy28iggwpxj5z.streamlit.app/). Viewer access is subject to the app's current Streamlit sharing permissions; if prompted to sign in, the deployment owner must enable public sharing.

---

## Project at a Glance

Retail businesses need to understand how sales behave across stores, departments, holidays, and changing economic conditions. This project builds an analytical workflow and an interactive dashboard to explore those questions.

The solution combines data preparation, exploratory and statistical analysis, feature engineering, machine learning forecasting, anomaly detection, store segmentation, and business recommendations.

| Project component | Implementation |
|---|---|
| Business domain | Retail analytics and store performance |
| Data scale | 421,570 sales records |
| Coverage | 45 stores, 81 departments, 143 weeks |
| Analysis period | February 2010 – October 2012 |
| Forecasting model | Tuned XGBoost Regressor |
| Additional methods | IQR, Isolation Forest, K-Means clustering |
| Interactive application | Four-page Streamlit dashboard |
| Deployment | Streamlit Community Cloud |

## Explore the Live Dashboard

**[Launch the Streamlit application](https://industrial-operations-business-intelligence-rikd7jy28iggwpxj5z.streamlit.app/)**

The dashboard is organized into four analytical views:

| Dashboard page | What it covers |
|---|---|
| **Executive Overview** | Business KPIs, dataset overview, forecasting performance, and headline findings |
| **Forecasting Analysis** | Actual vs. predicted sales, model evaluation, forecast errors, and department-level analysis |
| **Anomaly Detection** | Unusual sales observations identified using statistical and machine-learning approaches |
| **Store Segmentation** | Structural and behavioral store groups, cluster profiles, and comparative insights |

## Business Questions Addressed

- How do weekly sales vary across stores, departments, and time?
- How do holiday periods compare with non-holiday periods?
- How are sales patterns associated with external indicators such as temperature, fuel price, CPI, and unemployment?
- How accurately can weekly sales be forecast using historical and engineered features?
- Which observations exhibit unusual sales behavior and merit further investigation?
- Can stores be grouped by structural characteristics and sales behavior?
- How can analytical findings inform store-level business decisions?

## Dataset Overview

The analysis uses three source datasets:

| Dataset | Rows | Columns | Main information |
|---|---:|---:|---|
| Sales | 421,570 | 5 | Store, department, date, weekly sales, holiday flag |
| Stores | 45 | 3 | Store identifier, store type, store size |
| Features | 8,190 | 12 | Temperature, fuel price, markdowns, CPI, unemployment, holiday flag |

The integrated data covers **45 stores**, **81 departments**, and **143 weeks** from February 2010 to October 2012.

## Technical Stack

| Area | Tools and methods |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Statistical analysis | Hypothesis testing and descriptive statistics |
| Machine learning | Scikit-learn, XGBoost |
| Forecasting | Regression, lag features, rolling statistics, model comparison and tuning |
| Anomaly detection | Interquartile Range (IQR), Isolation Forest |
| Segmentation | K-Means clustering, feature-based store profiling |
| Data formats | CSV, Parquet, JSON |
| Interactive application | Streamlit |
| Development | Jupyter Notebook, Git, GitHub |

## Analytical Workflow

1. **Data understanding and quality checks** — inspected source schemas, data types, coverage, and consistency.
2. **Data integration and preparation** — combined sales, store, and external-feature data for analysis.
3. **Exploratory data analysis** — studied sales trends, store and department performance, holiday patterns, and external variables.
4. **Feature engineering** — prepared time-based, lag, and rolling statistical features for forecasting and downstream analysis.
5. **Statistical analysis** — investigated business hypotheses and interpreted observed group differences.
6. **Sales forecasting** — compared models, tuned an XGBoost regressor, and evaluated its test-set performance.
7. **Anomaly detection** — combined IQR and Isolation Forest results to flag unusual observations for review.
8. **Store segmentation** — developed structural and behavioral groupings and examined their profiles.
9. **Business recommendations** — translated analytical outputs into decision-support insights.
10. **Dashboard development and deployment** — presented the results through a multi-page Streamlit application.

## Forecasting Results

The final tuned XGBoost model was evaluated on **64,146 test observations** using a one-week-ahead rolling forecasting protocol.

| Metric | Tuned XGBoost test result |
|---|---:|
| Mean Absolute Error (MAE) | **1,211.13** |
| Root Mean Squared Error (RMSE) | **2,555.43** |
| R² | **0.9866** |
| Weighted Absolute Percentage Error (WAPE) | **7.54%** |

Against the project's evaluated baseline, the tuned model reduced MAE by approximately **22.45%** and WAPE by approximately **22.45%**.

**Evaluation context:** This is a one-week-ahead rolling forecast. Actual sales from the preceding week are assumed to be available when producing the next week's forecast. These results should not be interpreted as performance for a fixed-origin, multi-week forecast.

## Time-Series Cross-Validation

The repository includes a reproducible **four-fold expanding-window cross-validation** experiment over unique dates inside the training partition. It evaluates all six predefined XGBoost configurations on the same folds and reports fold-level and aggregate MAE, RMSE, R², WAPE, and mean forecast bias.

Install the full modeling stack with `pip install -r requirements-full.txt`, then run after generating `data/processed/forecast_ready_dataset.parquet`:

```bash
python python_files/time_series_cross_validation.py
```

The script writes:
- `outputs/forecasting/expanding_window_cv_report.json`
- `outputs/forecasting/expanding_window_cv_fold_results.csv`

All rows from a given week stay in one fold. The CV process uses Train only; it does not overwrite the existing selected model, Validation results, or Test results. The forecast protocol remains one-week-ahead rolling, assuming actual prior-week sales are available before the next forecast. This is not fixed-origin multi-week forecasting. The six candidates are a limited manual comparison, not an exhaustive search.

Run the fold-construction unit tests with `python -m unittest discover -s tests -v`. These tests validate temporal ordering and expanding-window behavior without fitting the models. For the feature, model, metric, split, and limitation rationale, see [Modeling Methodology](docs/Modeling_Methodology.md).

## Selected Findings

| Analysis | Result |
|---|---:|
| Observed holiday sales uplift | **7.13%** |
| Combined anomaly detections | **21,602** |
| Structural store clusters | **4** |
| Behavioral store clusters | **2** |

### Store segmentation visual

The following figures are generated by the project's structural and behavioral segmentation workflows.

<p align="center">
  <img src="outputs/store_segmentation/charts/store_segmentation_pca.png" alt="Structural store segmentation PCA visualization" width="85%">
  <br><em>Structural store segmentation — PCA projection of store clusters.</em>
</p>

<p align="center">
  <img src="outputs/behavioral_store_segmentation/charts/behavioral_store_segmentation_pca.png" alt="Behavioral store segmentation PCA visualization" width="85%">
  <br><em>Behavioral store segmentation — PCA projection of behavioral clusters.</em>
</p>

**Interpretation and limitations**

- The 7.13% holiday uplift is an observed association, not evidence that holidays caused the increase.
- The 21,602 anomaly detections are unusual observations flagged by the methods; they are not confirmed data errors, fraud, or operational incidents.
- Cluster assignments depend on the selected features and clustering method. They are exploratory groupings, not definitive business categories.
- Forecasting metrics are specific to the stated test split and rolling evaluation protocol.

## Repository Structure

The project files are organized at the repository root:

```text
Industrial-Operations-Business-Intelligence/
│
├── app.py
├── requirements.txt
├── requirements-full.txt
├── .gitignore
├── Integrated Retail Analytics for Store Optimization.ipynb
│
├── Dataset/
│   ├── Features data set.csv
│   ├── sales data-set.csv
│   ├── stores data-set.csv
│   └── retail_project/
│       ├── Features data set.csv
│       ├── sales data-set.csv
│       └── stores data-set.csv
│
├── data/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── anomaly_detection/
│   ├── behavioral_segmentation_sensitivity/
│   ├── behavioral_store_segmentation/
│   ├── business_recommendations/
│   ├── forecasting/
│   └── store_segmentation/
│
├── pages/
│   ├── 1_Executive_Overview.py
│   ├── 2_Forecasting_Analysis.py
│   ├── 3_Anomaly_Detection.py
│   └── 4_Store_Segmentation.py
│
├── python_files/
│   └── Analysis, modeling, validation, and image-generation scripts
│
└── utils/
    ├── __init__.py
    └── data_loader.py
```

## Run the Dashboard Locally

### Prerequisites

- Python 3.11 recommended
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/AmarSwarnkar/Industrial-Operations-Business-Intelligence.git
cd Industrial-Operations-Business-Intelligence
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dashboard dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will display a local address in the terminal, usually `http://localhost:8501`.

> The dashboard reads prepared Parquet and JSON artifacts from the repository's `data/` and `outputs/` directories. Keep the repository's expected artifact structure intact when running it locally.

## Skills Demonstrated

- Python-based data analysis and preprocessing
- Multi-source data integration
- Exploratory data analysis and visualization
- Statistical hypothesis testing
- Feature engineering for time-dependent data
- Regression modeling and hyperparameter tuning
- Forecast evaluation using MAE, RMSE, R², and WAPE
- Anomaly detection using statistical and machine-learning methods
- K-Means clustering and segment profiling
- Business interpretation and analytical storytelling
- Streamlit dashboard development and cloud deployment
- Reproducible project organization and Git/GitHub version control

## About the Author

**Amar Swarnkar**  
Aspiring Data Scientist | Machine Learning | Business Intelligence

I build data-driven projects that connect analytical methods with practical business questions. This project demonstrates an end-to-end workflow—from raw retail datasets and model evaluation to an interactive, deployed business intelligence application.

- **GitHub:** [AmarSwarnkar](https://github.com/AmarSwarnkar)
- **Project repository:** [Industrial Operations Business Intelligence](https://github.com/AmarSwarnkar/Industrial-Operations-Business-Intelligence)
- **Live dashboard:** [Open the Streamlit app](https://industrial-operations-business-intelligence-rikd7jy28iggwpxj5z.streamlit.app/)

---

*Developed as an applied data science and business analytics project.*
