# eda.py - Exploratory Data Analysis
# Generates various plots to understand the dataset before training

import os
import matplotlib
matplotlib.use("Agg")  # so it works without a display window
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    RESULTS_DIR, TARGET_COLUMN,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
)


def run_eda(df):
    """Run all EDA steps and save plots to results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    print("\n--- Running Exploratory Data Analysis ---")

    _plot_target_distribution(df)
    _plot_numerical_distributions(df)
    _plot_categorical_vs_target(df)
    _plot_correlation_heatmap(df)
    _plot_yield_over_years(df)

    print(f"All EDA plots saved to: {RESULTS_DIR}")


def _plot_target_distribution(df):
    """Histogram and box plot of the target variable (crop yield)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    axes[0].hist(df[TARGET_COLUMN].dropna(), bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    axes[0].set_xlabel("Yield (hg/ha)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Crop Yield")

    # Box plot
    axes[1].boxplot(df[TARGET_COLUMN].dropna(), vert=True)
    axes[1].set_ylabel("Yield (hg/ha)")
    axes[1].set_title("Crop Yield — Box Plot")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "target_distribution.png"), dpi=150)
    plt.close()
    print("  Saved: target_distribution.png")


def _plot_numerical_distributions(df):
    """Histograms showing how each numerical feature is distributed."""
    num_cols = NUMERICAL_FEATURES
    fig, axes = plt.subplots(1, len(num_cols), figsize=(5 * len(num_cols), 4))

    if len(num_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, num_cols):
        data = df[col].dropna()
        ax.hist(data, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {col}")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "numerical_distributions.png"), dpi=150)
    plt.close()
    print("  Saved: numerical_distributions.png")


def _plot_categorical_vs_target(df):
    """Box plots showing yield by crop type and by top countries."""

    # Yield by crop type
    plt.figure(figsize=(12, 6))
    order = df.groupby("Item")[TARGET_COLUMN].median().sort_values().index
    sns.boxplot(data=df, x="Item", y=TARGET_COLUMN, order=order, palette="viridis")
    plt.xticks(rotation=45, ha="right")
    plt.title("Crop Yield by Crop Type")
    plt.xlabel("Crop (Item)")
    plt.ylabel("Yield (hg/ha)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "yield_by_crop.png"), dpi=150)
    plt.close()
    print("  Saved: yield_by_crop.png")

    # Top 10 countries by median yield
    top_areas = df.groupby("Area")[TARGET_COLUMN].median().nlargest(10).index
    df_top = df[df["Area"].isin(top_areas)]

    plt.figure(figsize=(12, 6))
    order = df_top.groupby("Area")[TARGET_COLUMN].median().sort_values().index
    sns.boxplot(data=df_top, x="Area", y=TARGET_COLUMN, order=order, palette="viridis")
    plt.xticks(rotation=45, ha="right")
    plt.title("Crop Yield — Top 10 Countries by Median Yield")
    plt.xlabel("Country")
    plt.ylabel("Yield (hg/ha)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "yield_by_top_countries.png"), dpi=150)
    plt.close()
    print("  Saved: yield_by_top_countries.png")


def _plot_correlation_heatmap(df):
    """Heatmap showing correlation between numerical features and target."""
    numeric_df = df[NUMERICAL_FEATURES + [TARGET_COLUMN]].dropna()
    corr = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Heatmap (Numerical Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()
    print("  Saved: correlation_heatmap.png")


def _plot_yield_over_years(df):
    """Line chart of average crop yield over the years."""
    yearly = df.groupby("Year")[TARGET_COLUMN].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(yearly.index, yearly.values, marker="o", color="steelblue", linewidth=2)
    plt.xlabel("Year")
    plt.ylabel("Average Yield (hg/ha)")
    plt.title("Average Crop Yield Over Time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "yield_over_years.png"), dpi=150)
    plt.close()
    print("  Saved: yield_over_years.png")
