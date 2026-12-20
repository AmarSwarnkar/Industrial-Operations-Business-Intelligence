from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "project_diagrams"
OUTPUT_DIR.mkdir(exist_ok=True)

BG = "#061426"
PANEL = "#0B2038"
CYAN = "#39D9FF"
BLUE = "#2589FF"
GOLD = "#FFC857"
GREEN = "#43D9A3"
WHITE = "#EAF6FF"
MUTED = "#91AEC7"
GRID = "#173653"

plt.rcParams["font.family"] = "DejaVu Sans"


# ==========================================================
# BLUEPRINT DESIGN ENGINE
# ==========================================================

def create_canvas(title, subtitle):

    fig, ax = plt.subplots(figsize=(18, 10), dpi=180)

    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)

    ax.axis("off")

    # Background grid
    for x in np.arange(0, 18, 0.25):
        ax.plot(
            [x, x], [0, 10],
            color=GRID, linewidth=0.35, alpha=0.45
        )

    for y in np.arange(0, 10, 0.25):
        ax.plot(
            [0, 18], [y, y],
            color=GRID, linewidth=0.35, alpha=0.45
        )

    # Major grid
    for x in np.arange(0, 18, 1):
        ax.plot(
            [x, x], [0, 10],
            color=CYAN, linewidth=0.4, alpha=0.12
        )

    for y in np.arange(0, 10, 1):
        ax.plot(
            [0, 18], [y, y],
            color=CYAN, linewidth=0.4, alpha=0.12
        )

    ax.text(
        9, 9.35, title,
        color=WHITE,
        fontsize=23,
        fontweight="bold",
        ha="center"
    )

    ax.text(
        9, 8.85, subtitle,
        color=CYAN,
        fontsize=10,
        ha="center"
    )

    ax.plot(
        [0.5, 17.5], [8.5, 8.5],
        color=CYAN, linewidth=1, alpha=0.6
    )

    return fig, ax


def draw_card(ax, x, y, w, h, title, description, color=CYAN):

    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.15",
        facecolor=PANEL,
        edgecolor=color,
        linewidth=1.5
    )

    ax.add_patch(patch)

    ax.add_patch(FancyBboxPatch(
        (x, y + h - 0.55), w, 0.55,
        boxstyle="round,pad=0.10,rounding_size=0.12",
        facecolor=color,
        edgecolor=color,
        alpha=0.18
    ))

    ax.text(
        x + 0.18, y + h - 0.28,
        title,
        color=color,
        fontsize=10,
        fontweight="bold",
        va="center"
    )

    # Description
    lines = description.split("\n")

    start_y = y + h - 0.90

    for i, line in enumerate(lines):

        ax.text(
            x + 0.20,
            start_y - i * 0.34,
            "• " + line,
            color=WHITE,
            fontsize=8.3,
            va="center"
        )


def draw_arrow(ax, x1, y1, x2, y2, color=CYAN):

    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        color=color,
        linewidth=2
    )

    ax.add_patch(arrow)


def add_footer(ax, text):

    ax.plot(
        [0.5, 17.5], [0.85, 0.85],
        color=CYAN, alpha=0.45
    )

    ax.text(
        9, 0.48,
        text,
        color=MUTED,
        fontsize=8,
        ha="center"
    )


def save_diagram(fig, filename):

    destination = OUTPUT_DIR / filename

    fig.savefig(
        destination,
        dpi=180,
        bbox_inches="tight",
        facecolor=BG,
        pad_inches=0.15
    )

    plt.close(fig)

    print(f"Created: {destination.name}")


# ==========================================================
# GENERIC PROCESS DIAGRAM
# ==========================================================

def process_diagram(
    filename,
    title,
    subtitle,
    stages,
    footer
):

    fig, ax = create_canvas(title, subtitle)

    n = len(stages)

    gap = 0.35
    total_width = 16.8

    card_width = (total_width - gap * (n - 1)) / n

    start_x = 0.6
    y = 3.2
    height = 3.9

    positions = []

    for i, stage in enumerate(stages):

        x = start_x + i * (card_width + gap)

        positions.append(x)

        draw_card(
            ax,
            x,
            y,
            card_width,
            height,
            stage["title"],
            stage["description"],
            stage.get("color", CYAN)
        )

    for i in range(n - 1):

        draw_arrow(
            ax,
            positions[i] + card_width + 0.04,
            y + height / 2,
            positions[i + 1] - 0.06,
            y + height / 2
        )

    add_footer(ax, footer)

    save_diagram(fig, filename)


# ==========================================================
# 01. PROJECT ARCHITECTURE
# ==========================================================

process_diagram(
    "01_project_architecture.png",
    "INTEGRATED RETAIL ANALYTICS",
    "Complete end-to-end project architecture",
    [
        {
            "title": "DATA",
            "description": "Sales dataset\nStore information\nEconomic features\nHoliday indicators",
            "color": BLUE
        },
        {
            "title": "ENGINEERING",
            "description": "Data loading\nData validation\nData cleaning\nFeature creation",
            "color": CYAN
        },
        {
            "title": "ANALYTICS",
            "description": "Exploratory analysis\nStatistical testing\nBusiness patterns\nVisualizations",
            "color": GOLD
        },
        {
            "title": "MACHINE LEARNING",
            "description": "Sales forecasting\nAnomaly detection\nStore segmentation\nModel evaluation",
            "color": GREEN
        },
        {
            "title": "DEPLOYMENT",
            "description": "Saved models\nStreamlit dashboard\nInteractive insights\nBusiness decisions",
            "color": BLUE
        }
    ],
    "PLANNED ARCHITECTURE — EACH COMPONENT WILL BE IMPLEMENTED AND VALIDATED."
)


# ==========================================================
# 02. DATA SOURCES
# ==========================================================

process_diagram(
    "02_data_sources.png",
    "DATA SOURCES & DATA RELATIONSHIPS",
    "Understanding the three historical retail datasets",
    [
        {
            "title": "SALES DATA",
            "description": "421,570 records\nStore identifier\nDepartment identifier\nWeekly sales\nHoliday indicator",
            "color": BLUE
        },
        {
            "title": "FEATURE DATA",
            "description": "8,190 records\nStore and date\nTemperature\nFuel price\nMarkdowns\nCPI and unemployment",
            "color": CYAN
        },
        {
            "title": "STORE DATA",
            "description": "45 stores\nStore identifier\nStore type\nStore size",
            "color": GOLD
        },
        {
            "title": "INTEGRATION",
            "description": "Sales + Features\nJoin on Store and Date\nStore metadata\nJoin on Store\nValidated relationships",
            "color": GREEN
        }
    ],
    "EXPECTED INTEGRATED DATASET: 421,570 ROWS × 19 COLUMNS."
)


# ==========================================================
# 03. DATA PROCESSING
# ==========================================================

process_diagram(
    "03_data_processing.png",
    "DATA PROCESSING & QUALITY CONTROL",
    "From raw CSV files to an analysis-ready dataset",
    [
        {
            "title": "INGESTION",
            "description": "Read CSV files\nInspect dimensions\nInspect columns\nParse dates",
            "color": BLUE
        },
        {
            "title": "VALIDATION",
            "description": "Check data types\nCheck missing values\nCheck duplicates\nValidate keys",
            "color": CYAN
        },
        {
            "title": "CLEANING",
            "description": "Investigate missingness\nReview negative sales\nCheck unusual values\nAvoid blind deletion",
            "color": GOLD
        },
        {
            "title": "INTEGRATION",
            "description": "Merge sales/features\nMerge store metadata\nValidate join cardinality\nCheck row counts",
            "color": GREEN
        }
    ],
    "DATA QUALITY MUST BE VERIFIED BEFORE STATISTICAL OR MACHINE-LEARNING ANALYSIS."
)


# ==========================================================
# 04. EXPLORATORY DATA ANALYSIS
# ==========================================================

process_diagram(
    "04_exploratory_analysis.png",
    "EXPLORATORY DATA ANALYSIS",
    "Univariate, bivariate and multivariate investigation",
    [
        {
            "title": "UNIVARIATE",
            "description": "Sales distribution\nStore size distribution\nDepartment counts\nMissing-value patterns",
            "color": BLUE
        },
        {
            "title": "BIVARIATE",
            "description": "Sales vs holidays\nSales vs temperature\nSales vs markdowns\nStore size vs sales",
            "color": CYAN
        },
        {
            "title": "MULTIVARIATE",
            "description": "Sales by store/type\nDepartment comparisons\nSeasonality patterns\nExternal-factor analysis",
            "color": GOLD
        },
        {
            "title": "INTERPRETATION",
            "description": "Identify patterns\nCompare performance\nMeasure associations\nTranslate findings",
            "color": GREEN
        }
    ],
    "TARGET: 15+ MEANINGFUL VISUALIZATIONS WITH INSIGHTS AND BUSINESS IMPLICATIONS."
)


# ==========================================================
# 05. HYPOTHESIS TESTING
# ==========================================================

process_diagram(
    "05_hypothesis_testing.png",
    "STATISTICAL HYPOTHESIS TESTING",
    "Three testable business questions — final tests selected after data diagnostics",
    [
        {
            "title": "QUESTION 01",
            "description": "Do holiday weeks\nshow different sales\nthan non-holiday\nweeks?",
            "color": BLUE
        },
        {
            "title": "QUESTION 02",
            "description": "Do store types\nshow different\nsales distributions\nor averages?",
            "color": CYAN
        },
        {
            "title": "QUESTION 03",
            "description": "Are markdowns\nassociated with\nweekly sales after\ncontrolling context?",
            "color": GOLD
        },
        {
            "title": "TEST & REPORT",
            "description": "Define H0 and H1\nCheck assumptions\nSelect suitable test\nReport p-value\nEffect size and limits",
            "color": GREEN
        }
    ],
    "STATISTICAL SIGNIFICANCE IS NOT THE SAME AS BUSINESS IMPORTANCE OR CAUSATION."
)


# ==========================================================
# 06. FEATURE ENGINEERING
# ==========================================================

process_diagram(
    "06_feature_engineering.png",
    "FEATURE ENGINEERING & PREPROCESSING",
    "Preparing reliable inputs for machine-learning models",
    [
        {
            "title": "MISSING VALUES",
            "description": "Inspect missingness\nUnderstand markdowns\nStore/time-aware methods\nFit imputers on training data",
            "color": BLUE
        },
        {
            "title": "OUTLIERS",
            "description": "Inspect negative sales\nReview extreme values\nUse robust diagnostics\nPreserve valid observations",
            "color": CYAN
        },
        {
            "title": "FEATURE CREATION",
            "description": "Calendar features\nLagged sales\nRolling statistics\nStore and department\nHoliday indicators",
            "color": GOLD
        },
        {
            "title": "PREPROCESSING",
            "description": "Encode categories\nScale when required\nSelect features\nPrevent target leakage\nChronological split",
            "color": GREEN
        }
    ],
    "ALL TRANSFORMATIONS MUST BE FIT USING TRAINING DATA ONLY."
)


# ==========================================================
# 07. SALES FORECASTING
# ==========================================================

process_diagram(
    "07_sales_forecasting.png",
    "WEEKLY SALES FORECASTING",
    "Predicting future retail sales using historical patterns",
    [
        {
            "title": "HISTORICAL DATA",
            "description": "Store and department\nWeekly sales\nCalendar variables\nHoliday information\nEconomic features",
            "color": BLUE
        },
        {
            "title": "TIME FEATURES",
            "description": "Lagged sales\nRolling averages\nSeasonality\nCalendar effects\nPast-only information",
            "color": CYAN
        },
        {
            "title": "MODEL TRAINING",
            "description": "Naive baseline\nRandom Forest\nOther justified models\nTime-aware validation\nHyperparameter tuning",
            "color": GOLD
        },
        {
            "title": "FORECAST OUTPUT",
            "description": "Future sales estimates\nMAE and RMSE\nForecast comparison\nUncertainty where supported\nBusiness interpretation",
            "color": GREEN
        }
    ],
    "FORECASTS MUST BE EVALUATED ON FUTURE PERIODS NOT USED DURING TRAINING."
)


# ==========================================================
# 08. ANOMALY DETECTION
# ==========================================================

process_diagram(
    "08_anomaly_detection.png",
    "RETAIL SALES ANOMALY DETECTION",
    "Finding unusual sales behaviour across stores and departments",
    [
        {
            "title": "SALES HISTORY",
            "description": "Weekly sales\nStore identifier\nDepartment identifier\nCalendar context",
            "color": BLUE
        },
        {
            "title": "BASELINE PATTERNS",
            "description": "Seasonality\nStore differences\nDepartment behaviour\nExpected sales range",
            "color": CYAN
        },
        {
            "title": "DETECTION",
            "description": "Statistical thresholds\nIQR diagnostics\nIsolation Forest\nContextual review",
            "color": GOLD
        },
        {
            "title": "INVESTIGATION",
            "description": "Flag unusual weeks\nCompare nearby periods\nReview holidays\nCheck data quality\nPrioritize investigation",
            "color": GREEN
        }
    ],
    "AN ANOMALY IS A FLAG FOR INVESTIGATION — NOT AUTOMATIC PROOF OF AN ERROR."
)


# ==========================================================
# 09. STORE SEGMENTATION
# ==========================================================

process_diagram(
    "09_store_segmentation.png",
    "STORE & DEPARTMENT SEGMENTATION",
    "Discovering groups with similar retail performance",
    [
        {
            "title": "AGGREGATION",
            "description": "Store-level sales\nDepartment-level sales\nAverage weekly sales\nSales variability\nStore characteristics",
            "color": BLUE
        },
        {
            "title": "PREPARATION",
            "description": "Select meaningful features\nHandle missing values\nScale if required\nInspect distributions",
            "color": CYAN
        },
        {
            "title": "CLUSTERING",
            "description": "K-Means\nTest cluster counts\nCompare alternatives\nInspect cluster profiles",
            "color": GOLD
        },
        {
            "title": "VALIDATION",
            "description": "Silhouette score\nDavies-Bouldin index\nCalinski-Harabasz score\nBusiness interpretation",
            "color": GREEN
        }
    ],
    "CLUSTERS MUST BE STABLE, INTERPRETABLE AND USEFUL — NOT JUST VISUALLY ATTRACTIVE."
)


# ==========================================================
# 10. MODEL EVALUATION
# ==========================================================

process_diagram(
    "10_model_evaluation.png",
    "MACHINE-LEARNING MODEL EVALUATION",
    "Comparing models using reliable validation procedures",
    [
        {
            "title": "SPLITTING",
            "description": "Chronological holdout\nTraining period\nValidation period\nUnseen test period",
            "color": BLUE
        },
        {
            "title": "VALIDATION",
            "description": "TimeSeriesSplit\nCompare baselines\nTune parameters\nPrevent leakage",
            "color": CYAN
        },
        {
            "title": "METRICS",
            "description": "MAE\nRMSE\nR-squared\nWAPE where appropriate\nCluster metrics",
            "color": GOLD
        },
        {
            "title": "FINAL MODEL",
            "description": "Compare performance\nInterpret errors\nInspect importance\nSave using Joblib\nReload and sanity-check",
            "color": GREEN
        }
    ],
    "MODEL SELECTION WILL BE BASED ON TEST PERFORMANCE AND BUSINESS RELEVANCE."
)


# ==========================================================
# 11. STREAMLIT DEPLOYMENT
# ==========================================================

process_diagram(
    "11_streamlit_deployment.png",
    "STREAMLIT APPLICATION DEPLOYMENT",
    "Connecting validated analytics and saved models to an interactive application",
    [
        {
            "title": "DATA LAYER",
            "description": "Integrated dataset\nProcessed data\nData validation\nRefresh strategy",
            "color": BLUE
        },
        {
            "title": "MODEL LAYER",
            "description": "Saved model files\nFeature pipeline\nForecasting logic\nAnomaly logic\nSegmentation logic",
            "color": CYAN
        },
        {
            "title": "APPLICATION",
            "description": "Streamlit interface\nKPI overview\nForecast dashboard\nAnomaly reports\nSegmentation views",
            "color": GOLD
        },
        {
            "title": "ACCESS",
            "description": "Local browser access\nHosted deployment\nUsage instructions\nDependency management\nMonitoring and updates",
            "color": GREEN
        }
    ],
    "DEPLOYMENT FOLLOWS SUCCESSFUL MODEL VALIDATION — NOT THE OTHER WAY AROUND."
)


# ==========================================================
# 12. BUSINESS INTELLIGENCE
# ==========================================================

process_diagram(
    "12_business_intelligence.png",
    "FROM ANALYTICS TO BUSINESS DECISIONS",
    "Converting validated findings into practical retail actions",
    [
        {
            "title": "DISCOVER",
            "description": "Sales trends\nHoliday patterns\nStore differences\nDepartment behaviour",
            "color": BLUE
        },
        {
            "title": "PREDICT",
            "description": "Future sales\nDemand changes\nUnusual patterns\nPerformance risks",
            "color": CYAN
        },
        {
            "title": "RECOMMEND",
            "description": "Inventory review\nPromotion evaluation\nStore comparisons\nInvestigation priorities",
            "color": GOLD
        },
        {
            "title": "EVALUATE",
            "description": "Manager verification\nTrack actual outcomes\nMeasure KPIs\nReview model drift\nImprove decisions",
            "color": GREEN
        }
    ],
    "ANALYTICS SUPPORTS MANAGEMENT DECISIONS; IT DOES NOT AUTOMATICALLY EXECUTE THEM."
)


# ==========================================================
# COMPLETION REPORT
# ==========================================================

print("\n" + "=" * 65)
print("RETAIL ANALYTICS BLUEPRINT GENERATION COMPLETE")
print("=" * 65)

files = sorted(OUTPUT_DIR.glob("*.png"))

for file in files:
    print(f"{file.name:<38} {file.stat().st_size / 1024:>8.1f} KB")

print("-" * 65)
print(f"Total diagrams generated: {len(files)}")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 65)