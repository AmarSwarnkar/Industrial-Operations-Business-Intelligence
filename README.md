# Integrated Retail Analytics for Store Optimization

An end-to-end retail analytics and business intelligence project combining exploratory data analysis, statistical analysis, machine learning, sales forecasting, anomaly detection, store segmentation, and interactive dashboard development.

## Project Overview

Retail businesses generate large volumes of sales data across stores, departments, promotional periods, and economic conditions.

This project develops an analytical platform to investigate historical retail performance, identify sales patterns, forecast sales, detect unusual observations, and segment stores based on their characteristics and business behavior.

It also includes a multipage Streamlit dashboard that communicates analytical findings through interactive visualizations, performance indicators, and business recommendations.

## Business Objectives

- Analyze historical sales performance across stores and departments.
- Understand weekly, seasonal, and holiday-related sales patterns.
- Investigate relationships between sales and external economic indicators.
- Develop and evaluate machine learning forecasting models.
- Identify unusual sales observations using anomaly detection.
- Segment stores using structural and behavioral characteristics.
- Translate analytical findings into business recommendations.

## Dataset Overview

The project uses three primary datasets:

| Dataset | Rows | Columns |
|---|---:|---:|
| Sales | 421,570 | 5 |
| Stores | 45 | 3 |
| Features | 8,190 | 12 |

The data covers 45 stores, 81 departments, and 143 weeks, from February 2010 to October 2012.

### Dataset attributes

- **Sales:** Store, Department, Date, Weekly Sales, IsHoliday.
- **Stores:** Store, Type, Size.
- **Features:** Temperature, Fuel Price, MarkDown variables, CPI, Unemployment, IsHoliday.

## Technical Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Analysis | Hypothesis Testing |
| Forecasting | Machine Learning Regression |
| Anomaly Detection | IQR, Isolation Forest |
| Store Segmentation | Clustering and Behavioral Analysis |
| Data Storage | CSV, Parquet, JSON |
| Interactive Dashboard | Streamlit |
| Development Environment | Jupyter Notebook |

## Analytical Workflow

### 1. Data Preparation and Integration
- Inspected source datasets and their schemas.
- Evaluated data quality and consistency.
- Integrated sales, store, and external feature information.
- Prepared analytical datasets for subsequent stages.

### 2. Exploratory Data Analysis
- Examined sales distributions and trends.
- Investigated store- and department-level performance.
- Explored holiday-related sales behavior.
- Studied relationships between economic indicators and sales.

### 3. Feature Engineering
- Prepared forecasting-ready datasets.
- Developed analytical features for machine learning.
- Organized processed datasets for downstream modeling.

### 4. Statistical Analysis
- Investigated business hypotheses using statistical methods.
- Examined differences in sales behavior across relevant groups.
- Interpreted findings in the context of retail operations.

### 5. Sales Forecasting
- Developed and evaluated machine learning forecasting models.
- Performed model comparison and hyperparameter tuning.
- Evaluated the final tuned XGBoost model using test-set metrics.

### 6. Anomaly Detection
- Applied the Interquartile Range (IQR) method.
- Used Isolation Forest for machine learning-based anomaly detection.
- Combined anomaly findings for further investigation.

Anomalies represent unusual observations and should not automatically be interpreted as data errors or fraudulent activity.

### 7. Store Segmentation

Two complementary segmentation approaches were developed:

**Structural Segmentation**
- Groups stores using structural characteristics and sales-related features.
- Identifies four structural clusters.

**Behavioral Segmentation**
- Groups stores using sales efficiency, variability, holiday response, and historical trends.
- Identifies two behavioral clusters.

### 8. Business Recommendations

Integrated analytical findings into business recommendations to support retail performance evaluation and store-level decision-making.

## Model Performance

The final tuned XGBoost forecasting model achieved the following reported test-set results:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,211.13 |
| Root Mean Squared Error (RMSE) | 2,555.43 |
| R² Score | 0.9866 |
| Weighted Absolute Percentage Error (WAPE) | 7.54% |

These results represent the reported evaluation performance on this project's test set. They should be interpreted in the context of the forecasting target and validation methodology.

## Key Analytical Findings

| Finding | Result |
|---|---:|
| Sales Observations | 421,570 |
| Stores | 45 |
| Departments | 81 |
| Analysis Period | 143 weeks |
| Observed Holiday Sales Uplift | 7.13% |
| Combined Anomalies Detected | 21,602 |
| Structural Store Clusters | 4 |
| Behavioral Store Clusters | 2 |

**Interpretation notes:**

- The 7.13% holiday uplift represents an observed association between holiday and non-holiday weekly sales, not proof of a causal holiday effect.
- The 21,602 anomaly detections represent unusual observations identified through the combined detection approach, not confirmed errors.
- Forecasting performance is specific to the evaluation methodology used in this project.

## Interactive Streamlit Dashboard

The project includes four interactive dashboard sections:

1. **Executive Overview** — Dataset summary, key performance indicators, forecasting results, and business findings.
2. **Forecasting Analysis** — Model evaluation, prediction accuracy, forecast errors, and department-level analysis.
3. **Anomaly Detection** — Unusual sales observations identified through IQR and Isolation Forest.
4. **Store Segmentation** — Structural and behavioral store segmentation insights.

## Repository Structure

```text
Integrated-Retail-Analytics/
│
├── app.py
├── requirements.txt
├── requirements-full.txt
├── .gitignore
│
├── Integrated Retail Analytics for Store Optimization.ipynb
│
├── Dataset/
│   ├── Features data set.csv
│   ├── sales data-set.csv
│   └── stores data-set.csv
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
│   └── Analysis and modeling scripts
│
├── utils/
│   ├── __init__.py
│   └── data_loader.py
│
└── images/
```

## Installation and Local Execution

### Prerequisites
- Python 3.11 recommended.
- Git.
- pip.

### 1. Clone the repository

```bash
git clone https://github.com/AmarSwarnkar/Industrial-Operations-Business-Intelligence.git
```

### 2. Navigate to the project directory

```bash
cd Industrial-Operations-Business-Intelligence/Integrated-Retail-Analytics
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit.

## Skills Demonstrated

- Data cleaning and preprocessing.
- Exploratory data analysis.
- Data integration and feature engineering.
- Statistical hypothesis testing.
- Machine learning model development.
- Regression model evaluation.
- Hyperparameter tuning.
- Sales forecasting.
- Anomaly detection.
- Clustering and segmentation.
- Business intelligence and data visualization.
- Interactive dashboard development.
- Analytical reporting and business recommendations.
- Python project organization and GitHub version control.

## Learning Outcomes

Through this project, I developed practical experience in:

- Building an end-to-end analytical workflow.
- Understanding the relationship between data preparation and model performance.
- Comparing machine learning approaches for forecasting.
- Evaluating models using multiple regression metrics.
- Combining statistical and machine learning approaches for anomaly detection.
- Applying segmentation techniques to retail business problems.
- Communicating technical findings through an interactive dashboard.

## Author

**Amar Swarnkar**

Data Science | Machine Learning | Business Intelligence

GitHub: [AmarSwarnkar](https://github.com/AmarSwarnkar)

---

*This project was developed as part of practical data science and business analytics learning.*
