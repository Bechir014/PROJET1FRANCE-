"""Generate reproducible descriptive statistics and exploratory plots."""

import json
from pathlib import Path

import matplotlib

from predictive_maintenance.data import NUMERIC_FEATURES, TARGET, load_dataset


def run_eda(
    dataset_path: str | Path,
    *,
    output_dir: str | Path = "reports",
) -> dict[str, object]:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    data = load_dataset(dataset_path)
    report_dir = Path(output_dir)
    figures_dir = report_dir / "figures"
    metrics_dir = report_dir / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "missing_values_by_column": {
            column: int(count) for column, count in data.isna().sum().items()
        },
        "duplicate_rows": int(data.duplicated().sum()),
        "target_counts": {
            str(label): int(count)
            for label, count in data[TARGET].value_counts().sort_index().items()
        },
        "target_rate": float(data[TARGET].mean()),
        "numeric_describe": data[NUMERIC_FEATURES].describe().to_dict(),
        "correlations": data[NUMERIC_FEATURES + [TARGET]].corr().to_dict(),
    }
    with (metrics_dir / "eda_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    sns.set_theme(style="whitegrid")
    ax = sns.countplot(data=data, x=TARGET)
    ax.set(title="Machine failure target distribution", xlabel="Machine failure", ylabel="Rows")
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / "target_distribution.png", dpi=160)
    plt.close(ax.figure)

    data[NUMERIC_FEATURES].hist(figsize=(12, 8), bins=30, edgecolor="white")
    plt.suptitle("AI4I 2020 numeric feature distributions")
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_distributions.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        data[NUMERIC_FEATURES + [TARGET]].corr(),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
    )
    plt.title("Numeric feature and target correlations")
    plt.tight_layout()
    plt.savefig(figures_dir / "correlation_heatmap.png", dpi=160)
    plt.close()
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ai4i2020.csv")
    parser.add_argument("--output", default="reports")
    arguments = parser.parse_args()
    print(json.dumps(run_eda(arguments.data, output_dir=arguments.output), indent=2))

