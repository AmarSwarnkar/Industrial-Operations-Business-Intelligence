# Power BI model and dashboard build guide

## Environment and deliverable status

Power BI Desktop is a Windows desktop application and was not available in this Linux environment. This repository therefore contains the proposed semantic model, DAX measures, page designs, and export instructions—not a `.pbix`, published report, or screenshots. Create and validate those artifacts in Power BI Desktop after running the data preparation workflow.

## Load and model

1. Run the Python transformation to create `oee_daily.csv` and `downtime_events.csv`.
2. Import both files into Power BI. Ensure percentage columns remain decimal fractions and display them using percentage formatting.
3. Create `DimDate` with one row per calendar date and mark it as the date table.
4. Create `DimPeriod` with `baseline` and `post`.
5. Set single-direction, one-to-many relationships:
   - `DimDate[Date]` → `oee_daily[date]`
   - `DimDate[Date]` → `downtime_events[date]`
   - `DimPeriod[period]` → both fact tables' `period`
6. Keep the facts separate. Do not merge the event table into daily production rows.
7. Add measures from [`../powerbi/DAX_Measures.dax`](../powerbi/DAX_Measures.dax). Do not use a simple mean of daily percentages for period rollups.

## Executive-level pages

### 1. Executive Overview

- KPI cards: source OEE (planned-time weighted), availability, performance, quality, good units, rejected units, unplanned downtime minutes.
- Trend: source OEE by date, colored by period.
- Comparison: baseline versus post measures with clear period labels.
- Add a subtitle: “Descriptive comparison; not a causal estimate.”

### 2. Production & Quality

- Daily total and good quantities.
- Rejected quantity and reject rate trend.
- Period comparison by units, with denominator shown for rates.
- Do not call all rejects a single defect type; the source does not provide defect categories.

### 3. Downtime & Maintenance

- Pareto of downtime minutes by recorded stop reason.
- Downtime minutes by stop location and type.
- Event counts and duration trends.
- Call this an event/downtime view, not maintenance-work-order performance.

### 4. Cost Scenarios

- Add a separate, clearly labeled input table for user-approved cost per downtime hour and scrap cost per rejected unit.
- Show scenario results only when rates are populated; keep blank otherwise.
- Display the assumptions and currency alongside each result. Do not store scenario rates in the observed fact tables.

## Screenshots and publication

After building the `.pbix` using the reproduced data:

1. Validate measures against a small manually checked set of source rows.
2. Export each page from Power BI Desktop to PNG or capture genuine screenshots.
3. Place approved images in `reports/screenshots/`; add date, page name, and a note that data are from the cited public dataset.
4. Do not upload `.pbix` files containing imported data or publish the report to Power BI Service unless the dataset terms and user's publication approval permit it.
