# Integrated Retail Analytics for Store Optimization



An end-to-end retail analytics and business intelligence project combining exploratory data analysis, statistical analysis, machine learning, sales forecasting, anomaly detection, store segmentation and interactive dashboard development.



## Project Overview



Retail businesses generate large volumes of sales data across stores, departments, promotional periods and economic conditions. Converting this data into actionable business insights requires an integrated analytical approach.



This project develops an analytical platform to investigate historical retail performance, identify sales patterns, forecast future sales, detect unusual observations and segment stores based on their characteristics and business behavior.



The project also includes an interactive Streamlit dashboard that presents analytical findings through visualizations, performance indicators and business recommendations.



## Business Objectives



\- Analyze historical sales performance across stores and departments.

\- Understand weekly, seasonal and holiday-related sales patterns.

\- Investigate relationships between sales and external economic indicators.

\- Develop and evaluate machine learning forecasting models.

\- Identify unusual sales observations using anomaly detection.

\- Segment stores using structural and behavioral characteristics.

\- Translate analytical findings into actionable business recommendations.



## Dataset Overview



The project works with three primary datasets:



| Dataset | Description | Key Attributes |

|---|---|---|

| Sales Dataset | Historical weekly department-level sales | Store, Department, Date, Weekly Sales, IsHoliday |

| Stores Dataset | Store characteristics | Store, Type, Size |

| Features Dataset | Weekly external and promotional information | Temperature, Fuel Price, MarkDown variables, CPI, Unemployment, IsHoliday |



### Dataset Dimensions



| Dataset | Rows | Columns |

|---|---:|---:|

| Sales | 421,570 | 5 |

| Stores | 45 | 3 |

| Features | 8,190 | 12 |



The datasets are integrated to support exploratory analysis, feature engineering, forecasting and store-level analytical investigations.



## Technical Stack



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Data Manipulation | Pandas, NumPy |

| Data Visualization | Matplotlib, Seaborn, Plotly |

| Distributed Processing | Apache Spark / PySpark |

| Machine Learning | Scikit-learn, XGBoost |

| Statistical Analysis | Hypothesis Testing, Statistical Analysis |

| Forecasting | Machine Learning Regression |

| Anomaly Detection | IQR, Isolation Forest |

| Store Segmentation | Clustering and Behavioral Analysis |

| Data Storage | CSV, Parquet, JSON |

| Interactive Dashboard | Streamlit |

| Development Environment | Jupyter Notebook |



## Analytical Workflow



### 1. Data Preparation and Integration

\- Inspected the source datasets and their schemas.

\- Evaluated data quality and consistency.

\- Integrated sales, store and external feature information.

\- Prepared analytical datasets for subsequent stages.



### 2. Exploratory Data Analysis

\- Examined sales distributions and trends.

\- Investigated store- and department-level performance.

\- Explored holiday-related sales behavior.

\- Studied relationships between economic indicators and sales.



### 3. Feature Engineering

\- Prepared forecasting-ready datasets.

\- Developed analytical features for machine learning.

\- Organized processed datasets for downstream modeling.



### 4. Statistical Analysis

\- Investigated business hypotheses using statistical methods.

\- Examined differences in sales behavior across relevant groups.

\- Interpreted findings in the context of retail operations.



### 5. Sales Forecasting

\- Developed and evaluated machine learning forecasting models.

\- Performed model comparison and hyperparameter tuning.

\- Evaluated the final tuned XGBoost model using test-set metrics.



### 6. Anomaly Detection

\- Applied the Interquartile Range (IQR) method.

\- Used Isolation Forest for machine learning-based anomaly detection.

\- Combined anomaly findings for further investigation.



Anomalies represent unusual observations and should not automatically be interpreted as data errors or fraudulent activity.



### 7. Store Segmentation

Two complementary segmentation approaches were developed:



\*\*Structural Segmentation\*\*

\- Groups stores based on structural characteristics and sales-related features.

\- Identifies four structural clusters.



\*\*Behavioral Segmentation\*\*

\- Groups stores using sales efficiency, variability, holiday response and historical trends.

\- Identifies two behavioral clusters.



### 8. Business Recommendations

Integrated analytical findings into business recommendations to support retail performance evaluation and store-level decision-making.



## Model Performance



The final tuned XGBoost forecasting model achieved the following reported test-set results:



| Evaluation Metric | Result |

|---|---:|

| Mean Absolute Error (MAE) | 1,211.13 |

| Root Mean Squared Error (RMSE) | 2,555.43 |

| RÂ² Score | 0.9866 |

| Weighted Absolute Percentage Error (WAPE) | 7.54% |



These values represent the reported evaluation results for this project's test set. They should be interpreted in the context of the dataset, forecasting target and validation methodology.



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



\*\*Interpretation notes:\*\*



\- The 7.13% holiday uplift represents an observed association between holiday and non-holiday weekly sales, not proof of a causal holiday effect.

\- The 21,602 anomaly detections represent unusual observations identified through the combined detection approach, not confirmed errors.

\- Forecasting performance is specific to the evaluation methodology used in this project.



## Interactive Streamlit Dashboard



The project includes a multipage dashboard with the following sections:



1\. Executive Overview

2\. Forecasting Analysis

3\. Anomaly Detection

4\. Store Segmentation



The dashboard provides:

\- Key performance indicators.

\- Forecasting evaluation metrics.

\- Interactive charts.

\- Analytical reports.

\- Anomaly investigation outputs.

\- Store segmentation insights.



## Repository Structure



```text

Integrated-Retail-Analytics/

â”‚

â”œâ”€â”€ app.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ requirements-full.txt

â”œâ”€â”€ .gitignore

â”‚

â”œâ”€â”€ Integrated Retail Analytics for Store Optimization.ipynb

â”‚

â”œâ”€â”€ Dataset/

â”‚   â”œâ”€â”€ Features data set.csv

â”‚   â”œâ”€â”€ sales data-set.csv

â”‚   â””â”€â”€ stores data-set.csv

â”‚

â”œâ”€â”€ data/

â”‚   â””â”€â”€ processed/

â”‚

â”œâ”€â”€ models/

â”‚

â”œâ”€â”€ outputs/

â”‚   â”œâ”€â”€ anomaly\_detection/

â”‚   â”œâ”€â”€ behavioral\_segmentation\_sensitivity/

â”‚   â”œâ”€â”€ behavioral\_store\_segmentation/

â”‚   â”œâ”€â”€ business\_recommendations/

â”‚   â”œâ”€â”€ forecasting/

â”‚   â””â”€â”€ store\_segmentation/

â”‚

â”œâ”€â”€ pages/

â”‚   â”œâ”€â”€ 1\_Executive\_Overview.py

â”‚   â”œâ”€â”€ 2\_Forecasting\_Analysis.py

â”‚   â”œâ”€â”€ 3\_Anomaly\_Detection.py

â”‚   â””â”€â”€ 4\_Store\_Segmentation.py

â”‚

â”œâ”€â”€ python\_files/

â”‚   â””â”€â”€ Analysis and modeling scripts

â”‚

â”œâ”€â”€ utils/

â”‚   â”œâ”€â”€ \_\_init\_\_.py

â”‚   â””â”€â”€ data\_loader.py

â”‚

â””â”€â”€ images/

```



## Installation and Local Execution



### Prerequisites



\- Python 3.11 recommended.

\- Git.

\- pip.



### 1. Clone the repository



```bash

git clone https://github.com/AmarSwarnkar/Industrial-Operations-Business-Intelligence.git

```



### 2. Navigate to the project



```bash

cd Industrial-Operations-Business-Intelligence/Integrated-Retail-Analytics

```



### 3. Create a virtual environment



```bash

python -m venv .venv

```



Activate it:



Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



Linux/macOS:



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



This project demonstrates practical experience in:



\- Data cleaning and preprocessing.

\- Exploratory data analysis.

\- Data integration and feature engineering.

\- Statistical hypothesis testing.

\- Machine learning model development.

\- Regression model evaluation.

\- Hyperparameter tuning.

\- Sales forecasting.

\- Anomaly detection.

\- Clustering and segmentation.

\- Business intelligence and data visualization.

\- Interactive dashboard development.

\- Analytical reporting and business recommendations.

\- Python project organization and GitHub version control.



## Learning Outcomes



Through this project, I developed practical experience in transforming raw business datasets into structured analytical outputs.



Key learning areas include:



\- Building an end-to-end analytical workflow.

\- Understanding the relationship between data preparation and model performance.

\- Comparing machine learning approaches for forecasting.

\- Evaluating models using multiple regression metrics.

\- Combining statistical and machine learning approaches for anomaly detection.

\- Applying segmentation techniques to retail business problems.

\- Communicating technical findings through an interactive dashboard.



## Author



\*\*Amar Swarnkar\*\*



Data Science | Machine Learning | Business Intelligence



GitHub: \[AmarSwarnkar](https://github.com/AmarSwarnkar)



\---



\*This project was developed as part of practical data science and business analytics learning.\*
