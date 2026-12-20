from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "integrated_retail_data.parquet"
)

OUTPUT_DIR = ROOT / "outputs" / "hypothesis_testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def to_float(value):
    """Convert a numerical scalar into a standard Python float."""
    return float(np.asarray(value).item())


def clean_values(values):
    """Return finite numerical observations."""
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


def paired_confidence_interval(differences, confidence=0.95):

    differences = clean_values(differences)

    n = len(differences)
    mean_difference = to_float(np.mean(differences))
    standard_error = to_float(stats.sem(differences))

    critical_value = to_float(
        stats.t.ppf(
            (1 + confidence) / 2,
            df=n - 1
        )
    )

    margin = critical_value * standard_error

    return (
        mean_difference - margin,
        mean_difference + margin
    )


def hedges_correction(n):
    """Small-sample correction for Hedges' g."""
    return 1 - (3 / (4 * n - 9))


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    required_columns = [
        "Store",
        "Date",
        "Weekly_Sales",
        "IsHoliday",
        "Type",
        "Size"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("=" * 65)
    print("STATISTICAL HYPOTHESIS TESTING")
    print("=" * 65)

    print("Dataset:", df.shape)

    return df


# ============================================================
# 4. HYPOTHESIS 1
# HOLIDAY VS NON-HOLIDAY SALES
# ============================================================

def test_holiday_effect(df):

    print("\n" + "=" * 65)
    print("H1: HOLIDAY VS NON-HOLIDAY SALES")
    print("=" * 65)

    # Aggregate department sales into store-week sales.
    weekly = (
        df.groupby(
            ["Store", "Date", "IsHoliday"],
            as_index=False
        )["Weekly_Sales"]
        .sum()
    )

    # Calculate average weekly sales for each store
    # separately for holiday and non-holiday periods.
    store_means = (
        weekly.groupby(
            ["Store", "IsHoliday"]
        )["Weekly_Sales"]
        .mean()
        .unstack()
    )

    store_means = store_means.dropna()

    holiday = clean_values(
        store_means[True].to_numpy()
    )

    non_holiday = clean_values(
        store_means[False].to_numpy()
    )

    if len(holiday) < 2 or len(non_holiday) < 2:
        raise ValueError(
            "Insufficient paired observations for H1."
        )

    # Paired differences: one difference per store.
    differences = holiday - non_holiday

    # Paired t-test.
    result = stats.ttest_rel(
        holiday,
        non_holiday
    )

    mean_difference = to_float(
        np.mean(differences)
    )

    ci_lower, ci_upper = paired_confidence_interval(
        differences
    )

    # Paired effect size (Cohen's dz).
    difference_sd = to_float(
        np.std(differences, ddof=1)
    )

    if difference_sd == 0:
        hedges_g = 0.0
    else:
        cohens_dz = mean_difference / difference_sd

        correction = hedges_correction(
            len(differences)
        )

        hedges_g = cohens_dz * correction

    # Wilcoxon signed-rank sensitivity test.
    wilcoxon_result = stats.wilcoxon(
        holiday,
        non_holiday,
        alternative="two-sided"
    )

    holiday_mean = to_float(np.mean(holiday))
    non_holiday_mean = to_float(np.mean(non_holiday))

    t_statistic = to_float(result.statistic)
    p_value = to_float(result.pvalue)

    wilcoxon_statistic = to_float(
        wilcoxon_result.statistic
    )

    wilcoxon_p_value = to_float(
        wilcoxon_result.pvalue
    )

    print(f"Stores analysed: {len(differences)}")
    print(f"Holiday mean: {holiday_mean:,.2f}")
    print(f"Non-holiday mean: {non_holiday_mean:,.2f}")
    print(f"Mean difference: {mean_difference:,.2f}")

    print(
        f"95% CI: [{ci_lower:,.2f}, "
        f"{ci_upper:,.2f}]"
    )

    print(f"Paired t-statistic: {t_statistic:.4f}")
    print(f"Paired t-test p-value: {p_value:.8f}")
    print(f"Hedges' g: {hedges_g:.4f}")

    print(
        f"Wilcoxon p-value: {wilcoxon_p_value:.8f}"
    )

    return {
        "hypothesis": (
            "Difference in average store-level "
            "weekly sales between holiday "
            "and non-holiday periods"
        ),
        "primary_test": "Paired samples t-test",
        "sensitivity_test": "Wilcoxon signed-rank test",
        "sample_size_stores": int(len(differences)),
        "holiday_mean": holiday_mean,
        "non_holiday_mean": non_holiday_mean,
        "mean_difference": mean_difference,
        "confidence_interval_95": [
            to_float(ci_lower),
            to_float(ci_upper)
        ],
        "t_statistic": t_statistic,
        "p_value": p_value,
        "hedges_g": to_float(hedges_g),
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_p_value": wilcoxon_p_value,
        "reject_null": bool(p_value < ALPHA),
        "interpretation": (
            "Statistically significant difference"
            if p_value < ALPHA
            else "No statistically significant difference"
        ),
        "limitation": (
            "Store-level pairing reduces repeated-store "
            "dependence, but stores share calendar periods "
            "and common economic conditions."
        )
    }


# ============================================================
# 5. HYPOTHESIS 2
# STORE TYPE SALES DIFFERENCES
# ============================================================

def test_store_type(df):

    print("\n" + "=" * 65)
    print("H2: STORE TYPE SALES DIFFERENCES")
    print("=" * 65)

    # One observation per store.
    store_data = (
        df.groupby(
            ["Store", "Type"],
            as_index=False
        )["Weekly_Sales"]
        .sum()
    )

    groups = {
        str(store_type): clean_values(
            group["Weekly_Sales"].to_numpy()
        )
        for store_type, group
        in store_data.groupby("Type")
    }

    for store_type, values in groups.items():

        mean_value = to_float(np.mean(values))

        print(
            f"Type {store_type}: "
            f"{len(values)} stores, "
            f"mean total sales = {mean_value:,.2f}"
        )

    # Check equality of variances.
    levene = stats.levene(
        *groups.values(),
        center="median"
    )

    levene_statistic = to_float(levene.statistic)
    levene_p_value = to_float(levene.pvalue)

    print(
        f"\nLevene statistic: "
        f"{levene_statistic:.4f}"
    )

    print(
        f"Levene p-value: "
        f"{levene_p_value:.8f}"
    )

    # Welch's ANOVA does not assume equal variances.
    # SciPy 1.17 supports equal_var=False.
    test = stats.f_oneway(
        *groups.values(),
        equal_var=False
    )

    f_statistic = to_float(test.statistic)
    p_value = to_float(test.pvalue)

    # Descriptive eta-squared effect size.
    grand_mean = to_float(
        store_data["Weekly_Sales"].mean()
    )

    ss_between = sum(
        len(values)
        * (to_float(np.mean(values)) - grand_mean) ** 2
        for values in groups.values()
    )

    ss_total = to_float(
        np.sum(
            (
                store_data["Weekly_Sales"]
                - grand_mean
            ) ** 2
        )
    )

    eta_squared = (
        to_float(ss_between / ss_total)
        if ss_total > 0
        else 0.0
    )

    print("\nTest: Welch's One-way ANOVA")
    print(f"F-statistic: {f_statistic:.4f}")
    print(f"P-value: {p_value:.8f}")
    print(f"Eta squared (descriptive): {eta_squared:.4f}")

    print(
        "\nNote: Only 45 stores are available. "
        "Type C contains only six stores."
    )

    return {
        "hypothesis": (
            "Differences in total sales "
            "across store types"
        ),
        "test": "Welch's One-way ANOVA",
        "stores_per_type": {
            key: int(len(value))
            for key, value in groups.items()
        },
        "type_means": {
            key: to_float(np.mean(value))
            for key, value in groups.items()
        },
        "levene_statistic": levene_statistic,
        "levene_p_value": levene_p_value,
        "f_statistic": f_statistic,
        "p_value": p_value,
        "eta_squared_descriptive": eta_squared,
        "reject_null": bool(p_value < ALPHA),
        "interpretation": (
            "At least one store-type mean differs "
            "statistically"
            if p_value < ALPHA
            else "Insufficient evidence of differences "
                 "between store-type means"
        ),
        "limitation": (
            "The number of stores is small, particularly "
            "for Type C. Welch ANOVA tests an overall "
            "difference and does not identify which "
            "specific pairs differ."
        )
    }


# ============================================================
# 6. HYPOTHESIS 3
# STORE SIZE VS TOTAL SALES
# ============================================================

def test_store_size(df):

    print("\n" + "=" * 65)
    print("H3: STORE SIZE VS TOTAL SALES")
    print("=" * 65)

    store_data = (
        df.groupby(
            ["Store", "Size"],
            as_index=False
        )["Weekly_Sales"]
        .sum()
    )

    store_data = store_data.dropna(
        subset=["Size", "Weekly_Sales"]
    )

    size = clean_values(
        store_data["Size"].to_numpy()
    )

    sales = clean_values(
        store_data["Weekly_Sales"].to_numpy()
    )

    if len(size) != len(sales) or len(size) < 3:
        raise ValueError(
            "Insufficient valid store observations for H3."
        )

    # Pearson correlation.
    pearson = stats.pearsonr(
        size,
        sales
    )

    pearson_r = to_float(pearson.statistic)
    pearson_p = to_float(pearson.pvalue)

    # Spearman rank correlation.
    spearman = stats.spearmanr(
        size,
        sales
    )

    spearman_rho = to_float(spearman.statistic)
    spearman_p = to_float(spearman.pvalue)

    # Fisher z confidence interval for Pearson r.
    n = len(size)

    z = np.arctanh(pearson_r)

    standard_error = 1 / np.sqrt(n - 3)

    z_critical = to_float(
        stats.norm.ppf(1 - ALPHA / 2)
    )

    ci_lower = to_float(
        np.tanh(
            z - z_critical * standard_error
        )
    )

    ci_upper = to_float(
        np.tanh(
            z + z_critical * standard_error
        )
    )

    print(f"Stores analysed: {n}")

    print(
        f"Pearson correlation: "
        f"{pearson_r:.4f}"
    )

    print(
        f"Pearson p-value: "
        f"{pearson_p:.8g}"
    )

    print(
        f"Pearson 95% CI: "
        f"[{ci_lower:.4f}, {ci_upper:.4f}]"
    )

    print(
        f"Spearman correlation: "
        f"{spearman_rho:.4f}"
    )

    print(
        f"Spearman p-value: "
        f"{spearman_p:.8g}"
    )

    return {
        "hypothesis": (
            "Association between store size "
            "and total sales"
        ),
        "primary_test": "Pearson correlation",
        "robustness_test": "Spearman rank correlation",
        "sample_size": int(n),
        "pearson_correlation": pearson_r,
        "pearson_p_value": pearson_p,
        "pearson_confidence_interval_95": [
            ci_lower,
            ci_upper
        ],
        "spearman_correlation": spearman_rho,
        "spearman_p_value": spearman_p,
        "reject_null": bool(pearson_p < ALPHA),
        "interpretation": (
            "Statistically significant positive association"
            if pearson_p < ALPHA and pearson_r > 0
            else "No statistically significant positive "
                 "linear association"
        ),
        "limitation": (
            "Correlation does not establish causation. "
            "Store type, location and customer demand "
            "may also influence total sales."
        )
    }


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    df = load_data()

    results = {
        "significance_level": ALPHA,
        "H1_holiday_effect": test_holiday_effect(df),
        "H2_store_type": test_store_type(df),
        "H3_store_size": test_store_size(df)
    }

    output_file = (
        OUTPUT_DIR / "hypothesis_test_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("HYPOTHESIS TESTING COMPLETED")
    print("=" * 65)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()