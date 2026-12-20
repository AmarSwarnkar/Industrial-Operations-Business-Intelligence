from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "integrated_retail_data.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"

CHART_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    print("=" * 65)
    print("INTEGRATED RETAIL ANALYTICS - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Stores: {df['Store'].nunique()}")
    print(f"Departments: {df['Dept'].nunique()}")

    return df


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def prepare_data(df):

    df = df.copy()

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Quarter"] = df["Date"].dt.quarter
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Day_of_Week"] = df["Date"].dt.day_of_week

    return df


# ============================================================
# 4. CHART SAVING UTILITY
# ============================================================

def save_chart(filename):

    plt.tight_layout()

    output_path = CHART_DIR / filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# ============================================================
# 5. CHART 01 - OVERALL WEEKLY SALES TREND
# ============================================================

def chart_01_weekly_sales_trend(df):

    weekly_sales = (
        df.groupby("Date")["Weekly_Sales"]
        .sum()
        .sort_index()
    )

    plt.figure(figsize=(14, 6))

    plt.plot(
        weekly_sales.index,
        weekly_sales.values,
        linewidth=1.8
    )

    plt.title("Overall Weekly Retail Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Total Weekly Sales")

    save_chart("01_overall_weekly_sales_trend.png")


# ============================================================
# 6. CHART 02 - MONTHLY SALES TREND
# ============================================================

def chart_02_monthly_sales(df):

    monthly_sales = (
        df.groupby(["Year", "Month"])["Weekly_Sales"]
        .sum()
        .reset_index()
    )

    monthly_sales["Period"] = (
        monthly_sales["Year"].astype(str)
        + "-"
        + monthly_sales["Month"].astype(str).str.zfill(2)
    )

    plt.figure(figsize=(15, 6))

    sns.lineplot(
        data=monthly_sales,
        x="Period",
        y="Weekly_Sales",
        marker="o"
    )

    plt.title("Monthly Retail Sales Trend")
    plt.xlabel("Year-Month")
    plt.ylabel("Aggregated Weekly Sales")
    plt.xticks(rotation=75)

    save_chart("02_monthly_sales_trend.png")


# ============================================================
# 7. CHART 03 - YEARLY SALES COMPARISON
# ============================================================

def chart_03_yearly_sales(df):

    yearly_sales = (
        df.groupby("Year")["Weekly_Sales"]
        .sum()
        .reset_index()
    )

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=yearly_sales,
        x="Year",
        y="Weekly_Sales"
    )

    plt.title("Yearly Retail Sales Comparison")
    plt.xlabel("Year")
    plt.ylabel("Aggregated Weekly Sales")

    save_chart("03_yearly_sales_comparison.png")


# ============================================================
# 8. CHART 04 - HOLIDAY VS NON-HOLIDAY SALES
# ============================================================

def chart_04_holiday_sales(df):

    holiday_sales = (
        df.groupby("IsHoliday")["Weekly_Sales"]
        .mean()
        .reset_index()
    )

    holiday_sales["Category"] = holiday_sales["IsHoliday"].map(
        {True: "Holiday", False: "Non-Holiday"}
    )

    plt.figure(figsize=(8, 6))

    sns.barplot(
        data=holiday_sales,
        x="Category",
        y="Weekly_Sales"
    )

    plt.title("Average Department-Store Weekly Sales: Holiday Comparison")
    plt.xlabel("Period Type")
    plt.ylabel("Average Weekly Sales per Store-Department")

    save_chart("04_holiday_vs_nonholiday_sales.png")


# ============================================================
# 9. CHART 05 - STORE TYPE PERFORMANCE
# ============================================================

def chart_05_store_type(df):

    store_type_sales = (
        df.groupby("Type")["Weekly_Sales"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 6))

    sns.barplot(
        data=store_type_sales,
        x="Type",
        y="Weekly_Sales"
    )

    plt.title("Average Weekly Sales by Store Type")
    plt.xlabel("Store Type")
    plt.ylabel("Average Weekly Sales per Store-Department")

    save_chart("05_store_type_performance.png")


# ============================================================
# 10. CHART 06 - TOP 10 STORES
# ============================================================

def chart_06_top_stores(df):

    store_sales = (
        df.groupby("Store")["Weekly_Sales"]
        .sum()
        .nlargest(10)
        .sort_values()
        .reset_index()
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=store_sales,
        x="Weekly_Sales",
        y="Store"
    )

    plt.title("Top 10 Stores by Total Recorded Weekly Sales")
    plt.xlabel("Total Recorded Weekly Sales")
    plt.ylabel("Store")

    save_chart("06_top_10_stores.png")


# ============================================================
# 11. CHART 07 - BOTTOM 10 STORES
# ============================================================

def chart_07_bottom_stores(df):

    store_sales = (
        df.groupby("Store")["Weekly_Sales"]
        .sum()
        .nsmallest(10)
        .sort_values(ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=store_sales,
        x="Weekly_Sales",
        y="Store"
    )

    plt.title("Bottom 10 Stores by Total Recorded Weekly Sales")
    plt.xlabel("Total Recorded Weekly Sales")
    plt.ylabel("Store")

    save_chart("07_bottom_10_stores.png")


# ============================================================
# 12. CHART 08 - DEPARTMENT PERFORMANCE
# ============================================================

def chart_08_department_sales(df):

    department_sales = (
        df.groupby("Dept")["Weekly_Sales"]
        .sum()
        .nlargest(15)
        .sort_values()
        .reset_index()
    )

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=department_sales,
        x="Weekly_Sales",
        y="Dept"
    )

    plt.title("Top 15 Departments by Total Recorded Weekly Sales")
    plt.xlabel("Total Recorded Weekly Sales")
    plt.ylabel("Department")

    save_chart("08_top_15_departments.png")


# ============================================================
# 13. CHART 09 - SALES DISTRIBUTION
# ============================================================

def chart_09_sales_distribution(df):

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=df,
        x="Weekly_Sales",
        bins=100,
        kde=True
    )

    plt.title("Distribution of Weekly Sales")
    plt.xlabel("Weekly Sales")
    plt.ylabel("Frequency")

    save_chart("09_sales_distribution.png")


# ============================================================
# 14. CHART 10 - SALES OUTLIER INVESTIGATION
# ============================================================

def chart_10_sales_outliers(df):

    plt.figure(figsize=(12, 6))

    sns.boxplot(
        x=df["Weekly_Sales"]
    )

    plt.title("Weekly Sales Boxplot - Outlier Investigation")
    plt.xlabel("Weekly Sales")

    save_chart("10_sales_outlier_boxplot.png")


# ============================================================
# 15. CHART 11 - STORE SIZE VS SALES
# ============================================================

def chart_11_store_size_sales(df):

    store_data = (
        df.groupby(["Store", "Size"], as_index=False)
        ["Weekly_Sales"]
        .sum()
    )

    plt.figure(figsize=(10, 6))

    sns.regplot(
        data=store_data,
        x="Size",
        y="Weekly_Sales",
        scatter_kws={"alpha": 0.7}
    )

    plt.title("Relationship Between Store Size and Total Sales")
    plt.xlabel("Store Size")
    plt.ylabel("Total Recorded Weekly Sales")

    save_chart("11_store_size_vs_sales.png")


# ============================================================
# 16. CHART 12 - TEMPERATURE VS SALES
# ============================================================

def chart_12_temperature_sales(df):

    sample = df.sample(
        n=min(20000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=sample,
        x="Temperature",
        y="Weekly_Sales",
        alpha=0.25,
        s=15
    )

    plt.title("Temperature vs Weekly Sales")
    plt.xlabel("Temperature")
    plt.ylabel("Weekly Sales")

    save_chart("12_temperature_vs_sales.png")


# ============================================================
# 17. CHART 13 - FUEL PRICE VS SALES
# ============================================================

def chart_13_fuel_sales(df):

    sample = df.sample(
        n=min(20000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=sample,
        x="Fuel_Price",
        y="Weekly_Sales",
        alpha=0.25,
        s=15
    )

    plt.title("Fuel Price vs Weekly Sales")
    plt.xlabel("Fuel Price")
    plt.ylabel("Weekly Sales")

    save_chart("13_fuel_price_vs_sales.png")


# ============================================================
# 18. CHART 14 - ECONOMIC INDICATORS VS SALES
# ============================================================

def chart_14_economic_indicators(df):

    economic_data = (
        df.groupby("Date", as_index=False)
        .agg(
            Weekly_Sales=("Weekly_Sales", "sum"),
            CPI=("CPI", "mean"),
            Unemployment=("Unemployment", "mean")
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.scatterplot(
        data=economic_data,
        x="CPI",
        y="Weekly_Sales",
        ax=axes[0]
    )

    axes[0].set_title("CPI vs Total Weekly Sales")

    sns.scatterplot(
        data=economic_data,
        x="Unemployment",
        y="Weekly_Sales",
        ax=axes[1]
    )

    axes[1].set_title("Unemployment vs Total Weekly Sales")

    fig.suptitle("Economic Indicators and Retail Sales")

    plt.tight_layout()

    output_path = CHART_DIR / "14_economic_indicators_vs_sales.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved: 14_economic_indicators_vs_sales.png")


# ============================================================
# 19. CHART 15 - MARKDOWN VS SALES
# ============================================================

def chart_15_markdown_sales(df):

    markdown_columns = [
        "MarkDown1",
        "MarkDown2",
        "MarkDown3",
        "MarkDown4",
        "MarkDown5"
    ]

    markdown_data = df[markdown_columns].copy()

    markdown_data["Total_Markdown"] = (
        markdown_data.sum(axis=1, min_count=1)
    )

    markdown_data["Weekly_Sales"] = df["Weekly_Sales"]

    markdown_data = markdown_data.dropna(
        subset=["Total_Markdown", "Weekly_Sales"]
    )

    sample = markdown_data.sample(
        n=min(20000, len(markdown_data)),
        random_state=42
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=sample,
        x="Total_Markdown",
        y="Weekly_Sales",
        alpha=0.25,
        s=15
    )

    plt.title("Aggregate Markdown Activity vs Weekly Sales")
    plt.xlabel("Sum of Available Markdown Values")
    plt.ylabel("Weekly Sales")

    save_chart("15_markdown_vs_sales.png")


# ============================================================
# 20. EXPORT NUMERICAL SUMMARIES
# ============================================================

def export_summary_reports(df):

    reports = {}

    reports["overall_sales"] = (
        df["Weekly_Sales"]
        .describe()
        .to_dict()
    )

    reports["store_performance"] = (
        df.groupby("Store")["Weekly_Sales"]
        .agg(["sum", "mean", "median", "std", "count"])
        .sort_values("sum", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )

    reports["department_performance"] = (
        df.groupby("Dept")["Weekly_Sales"]
        .agg(["sum", "mean", "median", "count"])
        .sort_values("sum", ascending=False)
        .reset_index()
        .to_dict(orient="records")
    )

    reports["store_type_performance"] = (
        df.groupby("Type")["Weekly_Sales"]
        .agg(["sum", "mean", "median", "count"])
        .reset_index()
        .to_dict(orient="records")
    )

    reports["holiday_performance"] = (
        df.groupby("IsHoliday")["Weekly_Sales"]
        .agg(["mean", "median", "sum", "count"])
        .reset_index()
        .to_dict(orient="records")
    )

    reports["sales_quality"] = {
        "negative_sales": int((df["Weekly_Sales"] < 0).sum()),
        "zero_sales": int((df["Weekly_Sales"] == 0).sum()),
        "positive_sales": int((df["Weekly_Sales"] > 0).sum())
    }

    report_path = REPORT_DIR / "eda_summary.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(reports, file, indent=4, default=str)

    print("\nNumerical summary exported.")


# ============================================================
# 21. MAIN EXECUTION
# ============================================================

def main():

    df = load_data()

    df = prepare_data(df)

    print("\nGenerating 15 EDA visualizations...\n")

    chart_01_weekly_sales_trend(df)
    chart_02_monthly_sales(df)
    chart_03_yearly_sales(df)
    chart_04_holiday_sales(df)
    chart_05_store_type(df)
    chart_06_top_stores(df)
    chart_07_bottom_stores(df)
    chart_08_department_sales(df)
    chart_09_sales_distribution(df)
    chart_10_sales_outliers(df)
    chart_11_store_size_sales(df)
    chart_12_temperature_sales(df)
    chart_13_fuel_sales(df)
    chart_14_economic_indicators(df)
    chart_15_markdown_sales(df)

    export_summary_reports(df)

    print("\n" + "=" * 65)
    print("EDA VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nCharts saved in: {CHART_DIR}")
    print(f"Reports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()