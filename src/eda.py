"""Run Exploratory Data Analysis (EDA) on data/creditcard.csv.

Why a plain script with Agg backend?
- Runs fast without starting a Jupyter kernel.
- Saves plots to reports/ instead of opening GUI windows.
- Inspects raw data only (no scaling, modifying, or resampling).
"""

from pathlib import Path

import matplotlib

# Use non-interactive backend so plots save directly to PNG without GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import BASE_DIR, DATA_DIR


def main() -> None:
    """Load creditcard.csv, print key EDA stats, and save Amount plots."""
    data_path = DATA_DIR / "creditcard.csv"
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load raw dataset without altering any values
    df = pd.read_csv(data_path)

    # 1. Dataset shape
    n_rows, n_cols = df.shape
    print("=== 1. DATASET SHAPE ===")
    print(f"Rows: {n_rows:,} | Columns: {n_cols}")
    print(f"Column names: {list(df.columns)}\n")

    # 2. Class counts and fraud percentage
    class_counts = df["Class"].value_counts().sort_index()
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = (fraud_count / n_rows) * 100.0

    print("=== 2. CLASS COUNTS & FRAUD % ===")
    print(f"Legit (Class = 0): {legit_count:,}")
    print(f"Fraud (Class = 1): {fraud_count:,}")
    print(f"Fraud percentage: {fraud_pct:.4f}%\n")

    # 3. Missing values per column
    missing_per_col = df.isnull().sum()
    print("=== 3. MISSING VALUES PER COLUMN ===")
    print(missing_per_col.to_string())
    print(f"Total missing values: {int(missing_per_col.sum())}\n")

    # 4. Amount summary stats for Fraud vs Legit
    amount_summary = df.groupby("Class")["Amount"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95]
    )
    amount_summary.index = ["Legit (0)", "Fraud (1)"]
    print("=== 4. AMOUNT SUMMARY STATS (FRAUD VS LEGIT) ===")
    print(amount_summary.round(2).to_string())
    print()

    # 5. Save Amount distribution plot to reports/
    sns.set_theme(style="whitegrid")
    df_plot = df[["Amount", "Class"]].copy()
    df_plot["LogAmount"] = np.log1p(df_plot["Amount"])
    df_plot["Label"] = df_plot["Class"].map({0: "Legit (0)", 1: "Fraud (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Density histogram so both classes have equal area despite imbalance
    sns.histplot(
        data=df_plot,
        x="LogAmount",
        hue="Label",
        stat="density",
        common_norm=False,
        bins=50,
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title("Log(1 + Amount) Density: Legit vs Fraud")
    axes[0].set_xlabel("log(1 + Amount)")

    # Right: Boxplot on log scale to compare medians and spread
    sns.boxplot(
        data=df_plot,
        x="Label",
        y="LogAmount",
        ax=axes[1],
    )
    axes[1].set_title("Log(1 + Amount) Boxplot: Legit vs Fraud")
    axes[1].set_xlabel("Transaction Class")
    axes[1].set_ylabel("log(1 + Amount)")

    plot_path = reports_dir / "amount_distribution.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Saved Amount distribution plot to: {plot_path}")


if __name__ == "__main__":
    main()
