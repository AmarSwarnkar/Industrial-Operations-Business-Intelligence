# Modeling Methodology and Decision Log

This document records the analytical choices in the repository, why they are used, what they do **not** establish, and how to reproduce the experiments. It distinguishes implemented work from proposed extensions.

## 1. Analytical grain and business framing

The sales target is `Weekly_Sales` at the `Store × Dept × Date` grain. Store attributes are at store grain; economic and markdown attributes are at store-date grain. The integration keys follow those grains: sales-to-features on `Store + Date`, then store metadata on `Store`. Many-to-one validation is important because duplicate dimension keys would otherwise multiply sales rows and corrupt aggregates.

The project is observational. Associations between sales and holidays, markdowns, or economic variables are not causal effects. The available data does not contain inventory, stockouts, unit costs, gross margin, or replenishment outcomes; recommendations therefore remain decision-support hypotheses rather than measured financial impact.

## 2. Data quality and preparation

- Parse dates explicitly and standardize key types before joining.
- Validate uniqueness at the source grain before merging.
- Retain missing markdown values and create missingness indicators rather than silently treating an unrecorded markdown as zero. Missingness can reflect data availability, not necessarily absence of a promotion.
- Sort observations by store, department, and date before creating historical features.
- Check weekly continuity. A missing week must not be treated as a zero-sales week.

## 3. Feature engineering: rationale and leakage controls

| Feature family | Examples | Why included | Key caveat |
|---|---|---|---|
| Store/department | `Store`, `Dept`, `Type`, `Size` | Represent persistent differences in scale, format, and assortment | IDs are identifiers, not causal drivers |
| Calendar | `Year`, `Month`, `Quarter`, `WeekOfYear`, `DayOfWeek` | Represent trend and recurring calendar structure | Calendar features cannot capture every event |
| Holiday | `IsHoliday` | Represent known holiday-period context | Association is not causation |
| Sales lags | `Lag_1`, `Lag_2`, `Lag_4`, `Lag_13` | Capture recent and seasonal historical sales | Exact calendar offsets are required |
| Rolling statistics | `Rolling_Mean_4`, `Rolling_Mean_13`, `Rolling_Std_4` | Smooth short-term noise and represent recent level/volatility | Must exclude the current target |
| Markdown missingness | `MarkDown*_Missing` | Preserve signal about whether markdown data was recorded | Missingness indicators are not markdown-effect estimates |

The production feature engineering uses exact date offsets for lag features and a prior-period rolling window. The current target must never enter its own lag/rolling predictors. Forecast preparation excludes rows without `Lag_1`, because the defined one-week-ahead use case requires the preceding week's observation.

**Rolling-origin assumption:** The evaluation protocol is one-week-ahead rolling forecasting. At each forecast date, the actual prior week's sales are assumed to have become available. Therefore, a validation date may use actual sales from earlier dates in the same validation block once those weeks have elapsed. This is valid for rolling weekly operations but is not a fixed-origin forecast of many future weeks. A fixed-origin use case requires recursive predictions or a separately designed multi-horizon experiment.

## 4. Chronological partitions

The existing pipeline divides unique dates chronologically into 70% Train, 15% Validation, and 15% Test. Splitting by unique dates keeps all stores and departments from the same week together and avoids row-level temporal leakage.

- Train: fit candidate models and perform training-period cross-validation.
- Validation: compare/select configurations after CV.
- Test: final holdout reporting only; do not tune on it.

Historical project reports disclose that the baseline model's test metrics were calculated during development. The tuned XGBoost configuration was selected using validation, not the test metrics. Because the baseline test result was previously inspected, the test comparison is not a perfectly pristine, never-viewed benchmark. This disclosure is retained rather than hidden.

## 5. Expanding-window cross-validation

Run:

```bash
python python_files/time_series_cross_validation.py
```

The implementation uses four expanding-window folds over unique dates inside Train only. It begins with at least 50% of the Train dates, then evaluates consecutive later date blocks. Every observation from a given date is assigned to the same side of a fold. No random shuffling is used.

Each of the six predefined XGBoost configurations is fitted on each fold's expanding training window. The report includes fold-level MAE, RMSE, R², WAPE, mean forecast bias, observation counts, date boundaries, fit time, and per-configuration mean and sample standard deviation. The primary comparison metric is pooled WAPE across all disjoint out-of-fold validation observations, with pooled MAE as a tie-breaker. Fold-level mean and sample standard deviation are reported separately to describe temporal stability; they are not the ranking criterion.

The CV script deliberately does not overwrite the selected model or validation/test artifacts. CV is a robustness check across training-period windows; the existing chronological Validation partition remains a separate model-selection check. The six candidates are a **small, manually specified experiment**, not an exhaustive or randomized search.

### Metric interpretation

- **MAE:** average absolute sales error in the target's currency units.
- **RMSE:** penalizes large misses more strongly than MAE.
- **R²:** relative fit against the mean-target reference; it can be negative on difficult out-of-sample windows.
- **WAPE:** sum of absolute errors divided by sum of absolute actual sales; useful for aggregate scale-weighted error, but can hide poor performance in small departments.
- **Mean forecast bias:** mean(prediction − actual); positive means over-forecasting on average.

No single metric is sufficient. WAPE is used as the primary selection summary, MAE as a tie-breaker, while RMSE and bias expose different failure modes.

## 6. Why XGBoost

XGBoost is a gradient-boosted decision-tree regressor suited to tabular data with nonlinear interactions among store, department, calendar, and lag features. It can model threshold effects without requiring linearity assumptions and supports regularization and row/column subsampling.

It is not inherently a time-series model. Temporal validity comes from the feature construction and chronological evaluation protocol, not from the XGBoost algorithm itself. A high R² does not by itself establish generalization beyond this historical dataset.

## 7. Hyperparameter experiment

The six named configurations vary tree depth, estimator count, learning rate, minimum child weight, row/column subsampling, and L1/L2 regularization. The intent is to compare controlled complexity/regularization trade-offs. The existing validation experiment chooses the lowest validation WAPE, using MAE as a secondary criterion.

This is a limited manual candidate comparison. Further work could use a wider, budget-controlled search, but all search decisions must remain within Train/CV and Validation; Test must remain out of the search loop.

## 8. Anomaly detection and segmentation

IQR and Isolation Forest are used as screening methods to surface observations for investigation. An anomaly flag means statistically unusual under the selected method and features; it does not establish fraud, error, or an operational incident. Human/business validation and labelled outcomes are needed to assess precision and recall.

Structural and behavioral clustering answer different questions. Structural features represent relatively stable store characteristics; behavioral features summarize observed sales patterns. K-Means imposes a distance-based partition and requires scaling/feature choices. PCA plots are projections for visualization, not proof that clusters are naturally discrete or stable. Sensitivity analysis and business interpretability matter as much as a cluster score.

## 9. Reproducibility and artifact integrity

The Streamlit app consumes prepared data and saved outputs; it is not the training pipeline. Install dashboard dependencies with `requirements.txt`. Modeling dependencies are in `requirements-full.txt`. Run data preparation and modeling scripts in their documented order when regenerating artifacts.

The CV report and CSV are generated locally by the command above and are not claimed as completed until that command succeeds against the repository's Parquet data. The script records the fold metrics and runtime rather than embedding fabricated scores in documentation.

## 10. Known limitations and next experiments

1. Expand the search space and compare a simple seasonal-naive baseline under the same rolling-origin protocol.
2. Add fixed-origin multi-step evaluation if the operational requirement is to forecast several weeks without receiving actuals in between.
3. Use native categorical handling or compare robust encodings for nominal store/department identifiers; ordinal integer codes impose an artificial ordering.
4. Evaluate errors by store, department, holiday status, and sales scale, including low-volume groups.
5. Add inventory, stockout, price, promotion, margin, and supply data before making inventory/profit optimization claims.
6. Backtest on newer periods and, if possible, a second retail dataset.
