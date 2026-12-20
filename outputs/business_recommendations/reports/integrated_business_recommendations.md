# Integrated Retail Analytics for Store Optimization

## Phase 17: Integrated Business Recommendations

### 1. Executive Summary

The integrated dataset contains **421,570 observations**, covering **45 stores** and **81 departments**.
The observed period runs from **2010-02-05** to **2012-10-26**.
Total observed weekly sales across store-department records: **6,737,218,987.11**.

The project combines forecasting, anomaly detection, store segmentation, sales analysis, and data-quality assessment to support retail decision-making.

### 2. Store Performance

| Store | Type | Total Sales | Average Weekly Sales |
|---:|:---:|---:|---:|
| 20 | A | 301,397,792.46 | 29,508.30 |
| 4 | A | 299,543,953.38 | 29,161.21 |
| 14 | A | 288,999,911.34 | 28,784.85 |
| 13 | A | 286,517,703.80 | 27,355.14 |
| 2 | A | 275,382,440.98 | 26,898.07 |
| 10 | B | 271,617,713.89 | 26,332.30 |
| 27 | A | 253,855,916.88 | 24,826.98 |
| 6 | A | 223,756,130.64 | 21,913.24 |
| 1 | A | 222,402,808.85 | 21,710.54 |
| 39 | A | 207,445,542.47 | 21,000.76 |

**Business implication:** Compare stores with similar structural characteristics. Investigate differences in department mix, sales trends, and holiday response.

### 3. Department Performance

| Department | Total Sales | Sales Share | Stores |
|---:|---:|---:|---:|
| 92.0 | 483,943,341.87 | 7.18% | 45.0 |
| 95.0 | 449,320,162.52 | 6.67% | 45.0 |
| 38.0 | 393,118,136.92 | 5.84% | 45.0 |
| 72.0 | 305,725,152.21 | 4.54% | 45.0 |
| 90.0 | 291,068,463.68 | 4.32% | 45.0 |
| 40.0 | 288,936,022.05 | 4.29% | 45.0 |
| 2.0 | 280,611,174.43 | 4.17% | 45.0 |
| 91.0 | 216,781,705.73 | 3.22% | 45.0 |
| 13.0 | 197,321,569.95 | 2.93% | 45.0 |
| 8.0 | 194,280,780.73 | 2.88% | 45.0 |
| 94.0 | 189,912,450.33 | 2.82% | 45.0 |
| 4.0 | 167,146,745.58 | 2.48% | 45.0 |
| 93.0 | 159,698,663.19 | 2.37% | 43.0 |
| 7.0 | 155,477,562.75 | 2.31% | 45.0 |
| 79.0 | 141,396,544.14 | 2.10% | 45.0 |

**Business implication:** Use department-level demand patterns to support replenishment planning. Do not use sales volume alone as a profitability measure.

### 4. Holiday Sales Analysis

- Average holiday-observation sales: 17,035.82
- Average non-holiday-observation sales: 15,901.45
- Observed difference: 7.13%

**Recommendation:** Review store-level and department-level holiday response before allocating additional inventory, staffing, or promotional budgets.

**Limitation:** This is an observational comparison and does not prove that holidays caused the difference.

### 5. Forecasting

#### Tuned XGBoost — Test Performance

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,211.13 |
| Root Mean Squared Error (RMSE) | 2,555.43 |
| R-squared | 0.9866 |
| Weighted Absolute Percentage Error (WAPE) | 7.54% |
| Mean Forecast Bias | 48.83 |
| Test Observations | 64,146 |

#### Naive Baseline — Test Performance

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,561.82 |
| Root Mean Squared Error (RMSE) | 3,501.18 |
| R-squared | 0.9749 |
| Weighted Absolute Percentage Error (WAPE) | 9.73% |
| Mean Forecast Bias | 37.12 |
| Test Observations | 64,146 |

**WAPE improvement over the naive baseline: 22.45%**.
**MAE improvement over the naive baseline: 22.45%**.

**Forecasting protocol:** One-week-ahead rolling forecasting. Actual sales from the preceding week are assumed to be available when generating the next week's forecast. This is not a fixed-origin multi-week forecast.

**Methodological disclosure:** The naive baseline was evaluated on the test partition during an earlier development phase. The test partition was not used to tune or select the XGBoost configurations. This is disclosed for methodological transparency.

**Recommendation:** Pilot one-week-ahead forecasts in weekly replenishment planning, incorporating actual inventory and supplier lead-time information before operational use.

### 6. Anomaly Detection

- Combined anomaly observations: **21,602**
- Percentage of integrated observations: **5.12%**

**Recommendation:** Establish an exception-review process for unusual sales observations. Investigate promotions, returns, holidays, and data-quality issues before acting.

**Limitation:** Anomaly detection does not prove an observation is erroneous or fraudulent.

### 7. Store Segmentation

- Structural clusters: 4
- Behavioral clusters: 2
- Sensitivity analysis selected K: 4
- Sensitivity silhouette score: 0.3777
- Adjusted Rand Index: 0.5016

**Recommendation:** Use structural and behavioral profiles as complementary analytical views. Do not interpret either as proof of profitability or causal operational differences.

### 8. Data Quality and Promotional Analysis

- Negative sales observations: **1,285** (0.305%)
- Zero sales observations: **73** (0.017%)

Markdown missingness is calculated using unique Store-Date records from the integrated dataset, rather than expanded Store-Department-Date observations.

- **MarkDown1** missing: 64.57% (4,155 of 6,435 store-week records)
- **MarkDown2** missing: 74.56% (4,798 of 6,435 store-week records)
- **MarkDown3** missing: 68.21% (4,389 of 6,435 store-week records)
- **MarkDown4** missing: 69.46% (4,470 of 6,435 store-week records)
- **MarkDown5** missing: 64.34% (4,140 of 6,435 store-week records)

**Recommendation:** Improve markdown data completeness and investigate negative sales rather than automatically discarding or replacing these observations.

### 9. Consolidated Business Recommendations

#### 1. Demand Forecasting — High Priority

**Finding:** The selected XGBoost model provides one-week-ahead demand predictions.

**Recommended action:** Pilot weekly department-level forecasting for replenishment planning. Compare forecast quantities with actual sales and review forecast errors regularly.

**Evidence:** Test MAE: 1,211.13; Test WAPE: 7.54%; Test R²: 0.9866; Test observations: 64,146; baseline improvement: 22.45%

**Limitation:** The evaluation uses rolling one-week-ahead predictions with actual previous-week sales. It is not a fixed-origin multiweek forecast. Historical performance does not guarantee future accuracy.

#### 2. Inventory Planning — High Priority

**Finding:** Previous-week sales are a highly informative predictor in the selected forecasting model.

**Recommended action:** Use recent sales history as an input to weekly replenishment planning. Combine forecasts with inventory-on-hand, supplier lead times, stockout records, and safety-stock policies before placing orders.

**Evidence:** Phase 12 permutation importance identified Lag_1 as the strongest validation predictor.

**Limitation:** The dataset does not include inventory-on-hand, purchase orders, stockouts, or supplier lead times. Forecasted sales alone cannot determine optimal order quantities.

#### 3. Holiday Planning — High Priority

**Finding:** Average weekly sales during holiday observations were 7.13% different from non-holiday observations.

**Recommended action:** Use holiday periods as a planning signal. Examine store-level and department-level holiday response before allocating additional inventory, staffing, and promotional budgets.

**Evidence:** Calculated from observed Weekly_Sales grouped by IsHoliday.

**Limitation:** This is an observational comparison. Holiday and non-holiday weeks differ in calendar timing and other conditions. The difference does not establish a causal holiday effect.

#### 4. Store Performance — Medium Priority

**Finding:** Store 20 has the highest observed cumulative sales, while Store 33 has the lowest.

**Recommended action:** Investigate differences in department mix, store size, sales trends, and holiday response. Use the findings to identify practices that may be transferable across stores.

**Evidence:** Store-level cumulative sales and average weekly sales were calculated from the integrated dataset.

**Limitation:** Cumulative sales are affected by observation coverage, store size, and department composition. They are not equivalent to profitability or productivity.

#### 5. Department Optimization — High Priority

**Finding:** Department 92 has the highest observed cumulative sales.

**Recommended action:** Prioritize high-sales departments for detailed replenishment and demand planning. Investigate lower-sales departments using their store coverage, seasonality, and sales trends before considering assortment changes.

**Evidence:** Department-level cumulative sales and sales shares were calculated from the integrated dataset.

**Limitation:** Sales volume alone does not measure gross margin, contribution, inventory turnover, or profitability.

#### 6. Anomaly Monitoring — Medium Priority

**Finding:** 21,602 observations were included in the combined anomaly output.

**Recommended action:** Create an exception-review process for unusual store-department-week sales observations. Check promotions, holiday effects, returns, data entry, and operational events before taking corrective action.

**Evidence:** Phase 13 combined IQR and Isolation Forest anomaly results.

**Limitation:** Anomaly labels have no verified ground truth. An unusual observation is not necessarily an error or fraud. The combined output is the union of two detection methods.

#### 7. Store Segmentation — Medium Priority

**Finding:** Structural clustering identified groups associated with store type, size, and sales scale.

**Recommended action:** Use structural segments to organize store comparisons. Benchmark stores against others with similar structural characteristics rather than comparing every store directly.

**Evidence:** Phase 14 K-Means analysis selected four structural clusters with a silhouette score of approximately 0.5193.

**Limitation:** The clusters strongly reflected existing store types. They should not be interpreted as independently discovered customer or market segments.

#### 8. Behavioral Segmentation — Medium Priority

**Finding:** Behavioral clustering identified differences in sales variability, holiday response, and historical sales trends.

**Recommended action:** Use behavioral profiles to identify stores that may need different monitoring and planning approaches. Investigate stable stores, holiday-responsive stores, and stores with declining historical trends separately.

**Evidence:** Phase 15 identified two behavioral clusters. Phase 16 tested the grouping after removing sales per size.

**Limitation:** The behavioral clusters remain associated with store structure. The sensitivity model produced a small two-store cluster, which requires individual validation.

#### 9. Promotional Analytics — Medium Priority

**Finding:** Markdown variables contain substantial missingness, and some observed values are negative.

**Recommended action:** Improve promotion-data completeness and maintain clear definitions for markdown values. Track promotion dates, discount amounts, products, and campaign identifiers to support more reliable promotional evaluation.

**Evidence:** Phase 1 data validation identified approximately 50% to 64% missing values across markdown variables.

**Limitation:** The available data does not establish the causal effect of markdowns on sales. Missing markdown values must not automatically be interpreted as zero.

#### 10. Economic Monitoring — Low Priority

**Finding:** The dataset contains CPI and unemployment indicators.

**Recommended action:** Use economic indicators as contextual variables in exploratory reporting. Consider further analysis only after establishing appropriate geographic and temporal alignment.

**Evidence:** CPI and unemployment variables are present in the integrated dataset.

**Limitation:** These indicators do not independently establish the effect of economic conditions on store-level sales.

#### 11. Sales Data Quality — Medium Priority

**Finding:** 1,285 observations (0.305%) have negative sales.

**Recommended action:** Review negative-sales observations separately to distinguish returns, corrections, and possible data-quality issues. Preserve valid negative transactions in reporting.

**Evidence:** Negative sales observations were counted directly from Weekly_Sales.

**Limitation:** The dataset does not identify the reason for each negative observation.

### 10. Limitations and Future Data Requirements

- Historical sales do not establish future business performance.
- Sales volume is not equivalent to profitability.
- The dataset does not contain inventory-on-hand or stockout records.
- The dataset does not contain gross margin or operating costs.
- Holiday comparisons are observational, not causal.
- Anomaly detection has no verified ground-truth labels.
- Store segmentation is descriptive and based on only 45 stores.
- Markdown missing values must not automatically be treated as zero.
- Forecasting uses rolling one-week-ahead evaluation.
- The test baseline was evaluated earlier in the project; the final model test results should be interpreted with the documented evaluation protocol.

### 11. Recommended Future Data Collection

To improve the commercial value of the analysis, the following additional data would be useful:

- Inventory-on-hand and stockout records.
- Purchase orders and supplier lead times.
- Product-level transaction data.
- Selling prices and gross margins.
- Operating costs and staffing information.
- Promotion details and discount amounts.
- Product returns and transaction adjustments.
- Customer-level data, subject to privacy requirements.

### 12. Conclusion

The project demonstrates how historical retail sales data can support demand forecasting, performance monitoring, anomaly identification, and store segmentation. The recommendations provide a starting point for operational validation rather than guaranteed business outcomes.

---
Generated by Phase 17: Integrated Business Recommendations.