from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


ENV = load_env(ENV_PATH)
PRIMARY_DATA = ROOT / ENV.get("CSV_TRAIN_PATH", "data/processed/train_dataset_cleaned.csv")
FALLBACK_DATA = ROOT / ENV.get("CSV_RAW_DIR", "data/raw") / "train_dataset.csv"
FIGURE_DIR = ROOT / ENV.get("CSV_FIGURE_DIR", "reports/figures")

SECTOR_COLUMNS = [
    "iot",
    "ar_vr_gaming",
    "healthcare",
    "industry_4_0",
    "iot_devices",
    "public_safety",
    "smart_city_home",
    "smart_transportation",
    "smartphone",
]

COLUMN_MAP = {
    "lte/5g category": "lte_5g_category",
    "time": "time",
    "packet loss rate": "packet_loss_rate",
    "packet delay": "packet_delay",
    "iot": "iot",
    "lte/5g": "lte_5g",
    "gbr": "gbr",
    "non-gbr": "non_gbr",
    "ar/vr/gaming": "ar_vr_gaming",
    "healthcare": "healthcare",
    "industry 4.0": "industry_4_0",
    "iot devices": "iot_devices",
    "public safety": "public_safety",
    "smart city & home": "smart_city_home",
    "smart transportation": "smart_transportation",
    "smartphone": "smartphone",
    "slice type": "slice_type",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: COLUMN_MAP.get(column.strip().lower(), column.strip().lower().replace(" ", "_")) for column in df.columns}
    return df.rename(columns=renamed)


def load_dataset() -> pd.DataFrame:
    source = PRIMARY_DATA if PRIMARY_DATA.exists() else FALLBACK_DATA
    if not source.exists():
        raise FileNotFoundError("Expected cleaned or raw training dataset was not found.")
    print(f"Loading dataset: {source}")
    return normalize_columns(pd.read_csv(source))


def ensure_output_dir() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )


def save_plot(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


def binary_label_series(series: pd.Series, zero_label: str, one_label: str) -> pd.Series:
    return series.map({0: zero_label, 1: one_label}).fillna(series.astype(str))


def plot_slice_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    order = df["slice_type"].value_counts().sort_index().index
    ax = sns.countplot(data=df, x="slice_type", order=order, color="#1f77b4")
    ax.set(title="Slice Distribution", xlabel="Slice Type", ylabel="Count")
    for bar in ax.patches:
        ax.annotate(f"{int(bar.get_height())}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=9)
    save_plot("slice_distribution.png")


def plot_histogram(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[column], bins=30, kde=True, color="#2a9d8f")
    plt.title(title)
    plt.xlabel(column.replace("_", " ").title())
    plt.ylabel("Frequency")
    save_plot(filename)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    plt.figure(figsize=(11, 9))
    corr = df.select_dtypes(include=["number"]).corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, linewidths=0.5)
    plt.title("Correlation Heatmap")
    save_plot("correlation_heatmap.png")


def plot_sector_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    sector_counts = df[SECTOR_COLUMNS].sum().sort_values(ascending=False)
    ax = sns.barplot(x=sector_counts.index, y=sector_counts.values, color="#264653")
    ax.set(title="Sector Distribution", xlabel="Sector", ylabel="Count")
    plt.xticks(rotation=35, ha="right")
    save_plot("sector_distribution.png")


def plot_hourly_traffic(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    hourly = df.groupby("time").size().sort_index()
    sns.lineplot(x=hourly.index, y=hourly.values, marker="o", color="#e76f51")
    plt.title("Hourly Traffic")
    plt.xlabel("Time")
    plt.ylabel("Record Count")
    save_plot("hourly_traffic.png")


def plot_box_by_slice(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    plt.figure(figsize=(9, 5))
    ax = sns.boxplot(data=df, x="slice_type", y=column, hue="slice_type", palette="Set2", dodge=False, legend=False)
    if ax.legend_:
        ax.legend_.remove()
    plt.title(title)
    plt.xlabel("Slice Type")
    plt.ylabel(column.replace("_", " ").title())
    save_plot(filename)


def plot_pie(df: pd.DataFrame, column: str, title: str, filename: str, zero_label: str, one_label: str) -> None:
    plt.figure(figsize=(7, 7))
    counts = binary_label_series(df[column], zero_label, one_label).value_counts()
    plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90, colors=["#457b9d", "#f4a261"])
    plt.title(title)
    save_plot(filename)


def plot_sector_slice_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 6))
    stacked = df.groupby("slice_type")[SECTOR_COLUMNS].sum()
    stacked.plot(kind="bar", stacked=True, ax=plt.gca(), colormap="tab20")
    plt.title("Sector vs Slice Distribution")
    plt.xlabel("Slice Type")
    plt.ylabel("Count")
    plt.legend(title="Sector", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot("sector_slice_distribution.png")


def plot_scatter(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="packet_delay", y="packet_loss_rate", alpha=0.7, color="#6c757d")
    plt.title("Packet Delay vs Packet Loss")
    plt.xlabel("Packet Delay")
    plt.ylabel("Packet Loss Rate")
    save_plot("delay_vs_loss.png")


def plot_time_series(df: pd.DataFrame, y_col: str, title: str, filename: str, y_label: str) -> None:
    plt.figure(figsize=(8, 5))
    series = df.groupby("time")[y_col].mean().sort_index()
    sns.lineplot(x=series.index, y=series.values, marker="o", color="#1d3557")
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel(y_label)
    save_plot(filename)


def main() -> None:
    ensure_output_dir()
    setup_style()
    df = load_dataset()

    print("Generating figures...")
    plot_slice_distribution(df)
    plot_histogram(df, "packet_delay", "Packet Delay Histogram", "packet_delay_distribution.png")
    plot_histogram(df, "packet_loss_rate", "Packet Loss Histogram", "packet_loss_distribution.png")
    plot_correlation_heatmap(df)
    plot_sector_distribution(df)
    plot_hourly_traffic(df)
    plot_box_by_slice(df, "packet_delay", "Packet Delay by Slice", "packet_delay_by_slice.png")
    plot_box_by_slice(df, "packet_loss_rate", "Packet Loss by Slice", "packet_loss_by_slice.png")
    plot_pie(df, "gbr", "GBR vs Non GBR", "gbr_distribution.png", "Non GBR", "GBR")
    plot_pie(df, "lte_5g", "LTE vs 5G", "lte5g_distribution.png", "LTE", "5G")
    plot_sector_slice_distribution(df)
    plot_scatter(df)
    plot_time_series(df, "packet_delay", "Time vs Packet Delay", "time_vs_delay.png", "Average Packet Delay")
    plot_time_series(df, "packet_loss_rate", "Time vs Packet Loss", "time_vs_loss.png", "Average Packet Loss")
    print("EDA visualizations complete.")


if __name__ == "__main__":
    main()