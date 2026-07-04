import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def load_values(csv_path):
    frame = pd.read_csv(csv_path)
    if "values" not in frame.columns:
        raise ValueError('CSV must contain a numeric column called "values".')

    raw_count = len(frame)
    values = pd.to_numeric(frame["values"], errors="coerce").dropna()
    dropped = raw_count - len(values)
    if values.empty:
        raise ValueError('No valid numeric values found in the "values" column.')
    return values.astype(float), dropped


def compute_summary(values):
    mode_values = values.mode()
    mode_display = ", ".join(str(v) for v in mode_values.tolist()) if not mode_values.empty else "none"
    return {
        "count": int(values.count()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "mode": mode_display,
        "variance": float(values.var(ddof=1)),
        "std_dev": float(values.std(ddof=1)),
        "skewness": float(stats.skew(values, bias=False)) if len(values) > 2 else float("nan"),
    }


def plot_distribution(values):
    mean = values.mean()
    std = values.std(ddof=1)
    x = np.linspace(values.min(), values.max(), 300)
    pdf = stats.norm.pdf(x, mean, std) if std > 0 else np.zeros_like(x)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(10, 6))
    plt.hist(values, bins="auto", density=True, alpha=0.65, color="tab:blue", label="Data histogram")
    if std > 0:
        plt.plot(x, pdf, color="tab:red", linewidth=2, label="Fitted normal curve")
    plt.title("Distribution of values")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


def print_report(summary, dropped, t_stat, p_value, hypothetical_mean):
    print("Dataset Summary")
    print("=" * 40)
    print(f"Count: {summary['count']}")
    print(f"Missing/non-numeric rows ignored: {dropped}")
    print(f"Mean: {summary['mean']:.6f}")
    print(f"Median: {summary['median']:.6f}")
    print(f"Mode: {summary['mode']}")
    print(f"Variance: {summary['variance']:.6f}")
    print(f"Standard deviation: {summary['std_dev']:.6f}")
    print(f"Skewness: {summary['skewness']:.6f}")
    print()
    print("One-sample t-test")
    print("=" * 40)
    print(f"Hypothetical mean: {hypothetical_mean}")
    print(f"t-statistic: {t_stat:.6f}")
    print(f"p-value: {p_value:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Analyze a CSV column named values.")
    parser.add_argument("csv_path", help="Path to the CSV file.")
    parser.add_argument("--mu", type=float, required=True, help="Hypothetical mean for one-sample t-test.")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib display.")
    args = parser.parse_args()

    values, dropped = load_values(args.csv_path)
    summary = compute_summary(values)
    t_stat, p_value = stats.ttest_1samp(values, popmean=args.mu, nan_policy="omit")
    print_report(summary, dropped, float(t_stat), float(p_value), args.mu)

    if not args.no_plot:
        plot_distribution(values)


if __name__ == "__main__":
    main()
