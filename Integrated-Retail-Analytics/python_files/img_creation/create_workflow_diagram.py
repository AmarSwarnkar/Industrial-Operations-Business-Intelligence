import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib import patheffects
from pathlib import Path

# ============================================================
# INTEGRATED RETAIL ANALYTICS — BLUEPRINT DESIGN
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "project_workflow.png"

# High-resolution landscape canvas
fig, ax = plt.subplots(figsize=(20, 13), dpi=200)

BG = "#061426"
PANEL = "#0B2038"
PANEL_LIGHT = "#102B49"
CYAN = "#39D9FF"
BLUE = "#2589FF"
GOLD = "#FFC857"
GREEN = "#43D9A3"
WHITE = "#EAF6FF"
MUTED = "#91AEC7"
GRID = "#173653"

fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 20)
ax.set_ylim(0, 13)
ax.axis("off")

# ============================================================
# BACKGROUND BLUEPRINT GRID
# ============================================================

for x in np.arange(0, 20, 0.25):
    ax.plot([x, x], [0, 13], color=GRID,
            linewidth=0.35, alpha=0.38, zorder=0)

for y in np.arange(0, 13, 0.25):
    ax.plot([0, 20], [y, y], color=GRID,
            linewidth=0.35, alpha=0.38, zorder=0)

for x in np.arange(0, 20, 1):
    ax.plot([x, x], [0, 13], color=CYAN,
            linewidth=0.45, alpha=0.12, zorder=0)

for y in np.arange(0, 13, 1):
    ax.plot([0, 20], [y, y], color=CYAN,
            linewidth=0.45, alpha=0.12, zorder=0)


# ============================================================
# DESIGN FUNCTIONS
# ============================================================

def glow_text(x, y, text, size, color=WHITE,
              weight="normal", ha="left"):

    t = ax.text(
        x, y, text,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va="center",
        zorder=10
    )

    t.set_path_effects([
        patheffects.withStroke(
            linewidth=2.5,
            foreground=color,
            alpha=0.13
        )
    ])


def card(x, y, w, h, title, lines, accent=CYAN):

    # Outer border
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.13,rounding_size=0.16",
        linewidth=1.5,
        edgecolor=accent,
        facecolor=PANEL,
        alpha=0.97,
        zorder=2
    )
    ax.add_patch(patch)

    # Header strip
    header = FancyBboxPatch(
        (x, y + h - 0.55), w, 0.55,
        boxstyle="round,pad=0.10,rounding_size=0.13",
        linewidth=0,
        facecolor=accent,
        alpha=0.15,
        zorder=3
    )
    ax.add_patch(header)

    glow_text(
        x + 0.20, y + h - 0.28,
        title, 11.5, accent, "bold"
    )

    # Header divider
    ax.plot(
        [x + 0.15, x + w - 0.15],
        [y + h - 0.64, y + h - 0.64],
        color=accent,
        linewidth=0.8,
        alpha=0.55,
        zorder=4
    )

    # Content
    start_y = y + h - 0.95

    for i, line in enumerate(lines):
        yy = start_y - i * 0.34

        ax.add_patch(Circle(
            (x + 0.22, yy + 0.015),
            radius=0.035,
            facecolor=accent,
            edgecolor="none",
            zorder=5
        ))

        glow_text(
            x + 0.38, yy,
            line, 8.8, WHITE
        )


def connector(x1, y1, x2, y2, color=CYAN):

    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=19,
        linewidth=2.0,
        color=color,
        zorder=6
    )

    arrow.set_path_effects([
        patheffects.withStroke(
            linewidth=7,
            foreground=color,
            alpha=0.13
        )
    ])

    ax.add_patch(arrow)


def section_label(x, y, number, title, color=CYAN):

    glow_text(x, y, number, 11, GOLD, "bold")
    glow_text(x + 0.48, y, title, 13, color, "bold")


# ============================================================
# TOP HEADER
# ============================================================

glow_text(
    10, 12.35,
    "INTEGRATED RETAIL ANALYTICS",
    28, WHITE, "bold", "center"
)

glow_text(
    10, 11.91,
    "SYSTEM ARCHITECTURE  /  DATA INTELLIGENCE  /  DEPLOYMENT BLUEPRINT",
    10, CYAN, "bold", "center"
)

ax.plot(
    [1, 19], [11.55, 11.55],
    color=CYAN, linewidth=1.2, alpha=0.7
)

glow_text(
    1.1, 11.25,
    "PROJECT FLOW",
    10, GOLD, "bold"
)

glow_text(
    18.9, 11.25,
    "PYTHON  |  MACHINE LEARNING  |  STREAMLIT",
    8.5, MUTED, "bold", "right"
)


# ============================================================
# MAIN PIPELINE
# ============================================================

Y = 7.75
H = 2.85
W = 3.25

X = [0.45, 4.55, 8.65, 12.75, 16.85]

card(
    X[0], Y, W, H,
    "01  DATA SOURCES",
    [
        "Sales: weekly store / department data",
        "Stores: type and physical size",
        "Features: dates and holidays",
        "Markdown promotional indicators",
        "Temperature and economic variables"
    ],
    BLUE
)

card(
    X[1], Y, W, H,
    "02  DATA ENGINEERING",
    [
        "CSV ingestion and schema validation",
        "Date parsing and quality checks",
        "Missing-value investigation",
        "Duplicate and key validation",
        "Data integration and feature creation"
    ],
    CYAN
)

card(
    X[2], Y, W, H,
    "03  ANALYTICS & ML",
    [
        "Exploratory data analysis",
        "15+ meaningful visualizations",
        "Three hypothesis tests",
        "Weekly sales forecasting",
        "Anomaly detection",
        "Store / department segmentation"
    ],
    GOLD
)

card(
    X[3], Y, W, H,
    "04  MODEL VALIDATION",
    [
        "Chronological train / test split",
        "Time-aware cross-validation",
        "Baseline and model comparison",
        "MAE / RMSE / business metrics",
        "Explainability and sanity checks",
        "Model saving and reloading"
    ],
    GREEN
)

card(
    X[4], Y, W, H,
    "05  APPLICATION",
    [
        "Streamlit interactive dashboard",
        "Executive sales overview",
        "Forecast and anomaly views",
        "Store / department comparisons",
        "Evidence-based recommendations",
        "Local or hosted deployment"
    ],
    BLUE
)

# Connections
for i in range(4):
    connector(
        X[i] + W + 0.07, Y + 1.42,
        X[i + 1] - 0.09, Y + 1.42
    )


# ============================================================
# ANALYTICAL MODULES
# ============================================================

ax.plot(
    [0.6, 19.4], [7.25, 7.25],
    color=CYAN, linewidth=0.8, alpha=0.45
)

glow_text(
    0.7, 6.92,
    "ANALYTICAL INTELLIGENCE MODULES",
    13, WHITE, "bold"
)

modules = [
    (
        "FORECASTING",
        "Estimate future weekly sales",
        "Support demand and inventory planning",
        CYAN
    ),
    (
        "ANOMALY DETECTION",
        "Flag unusual sales patterns",
        "Investigate spikes and unexpected drops",
        GOLD
    ),
    (
        "SEGMENTATION",
        "Group similar stores / departments",
        "Compare operational performance",
        GREEN
    ),
    (
        "DRIVER ANALYSIS",
        "Study holidays and external factors",
        "Explore associations with weekly sales",
        BLUE
    )
]

module_x = [0.65, 5.35, 10.05, 14.75]

for x, (title, line1, line2, color) in zip(module_x, modules):

    ax.add_patch(FancyBboxPatch(
        (x, 5.45), 4.25, 1.05,
        boxstyle="round,pad=0.12",
        facecolor=PANEL_LIGHT,
        edgecolor=color,
        linewidth=1.2,
        zorder=2
    ))

    glow_text(x + 0.18, 6.20, title, 10, color, "bold")
    glow_text(x + 0.18, 5.85, line1, 8.3, WHITE)
    glow_text(x + 0.18, 5.59, line2, 7.8, MUTED)


# ============================================================
# DEPLOYMENT AND OPERATION
# ============================================================

ax.plot(
    [0.6, 19.4], [5.05, 5.05],
    color=CYAN, linewidth=0.8, alpha=0.45
)

glow_text(
    0.7, 4.73,
    "DEPLOYMENT & REAL-WORLD OPERATION",
    13, WHITE, "bold"
)

card(
    0.65, 2.05, 5.7, 2.25,
    "USER WORKFLOW",
    [
        "Open the Streamlit application in a browser",
        "Choose store, department or date range",
        "Explore historical sales and visualizations",
        "Review forecasts and anomaly flags",
        "Use recommendations as decision support"
    ],
    CYAN
)

card(
    7.15, 2.05, 5.7, 2.25,
    "TECHNOLOGY FOUNDATION",
    [
        "Python, Pandas and NumPy",
        "Matplotlib, Seaborn and Plotly",
        "Scikit-learn, SciPy and Statsmodels",
        "Joblib for model persistence",
        "Streamlit for interactive deployment"
    ],
    GOLD
)

card(
    13.65, 2.05, 5.7, 2.25,
    "PROJECT DELIVERABLES",
    [
        "Executable AlmaBetter notebook",
        "Reusable Python source modules",
        "Evaluated and saved model artifacts",
        "Interactive Streamlit application",
        "README, requirements and GitHub repository"
    ],
    GREEN
)


# ============================================================
# BUSINESS OBJECTIVE / FOOTER
# ============================================================

ax.plot(
    [0.6, 19.4], [1.55, 1.55],
    color=CYAN, linewidth=0.8, alpha=0.45
)

glow_text(
    10, 1.15,
    "BUSINESS OBJECTIVE",
    11, GOLD, "bold", "center"
)

glow_text(
    10, 0.78,
    "BETTER FORECASTS   •   EARLIER ANOMALY DISCOVERY   •   SMARTER STORE DECISIONS",
    10, WHITE, "bold", "center"
)

glow_text(
    10, 0.34,
    "PLANNED ARCHITECTURE — ALL MODELS, METRICS AND DEPLOYMENT WILL BE VALIDATED DURING IMPLEMENTATION",
    7.5, MUTED, "normal", "center"
)

# Blueprint border
ax.add_patch(FancyBboxPatch(
    (0.15, 0.12), 19.7, 12.8,
    boxstyle="round,pad=0.02",
    fill=False,
    edgecolor=CYAN,
    linewidth=0.8,
    alpha=0.55,
    zorder=20
))

# ============================================================
# EXPORT
# ============================================================

plt.savefig(
    OUTPUT,
    dpi=200,
    bbox_inches="tight",
    facecolor=BG,
    pad_inches=0.15
)

plt.close(fig)

print("\n" + "=" * 55)
print("BLUEPRINT GENERATED SUCCESSFULLY")
print("=" * 55)
print(f"Output: {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / 1024:.2f} KB")
print("=" * 55)