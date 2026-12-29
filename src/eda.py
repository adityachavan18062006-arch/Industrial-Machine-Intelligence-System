
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

sns.set_theme(style="whitegrid")

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Basic information
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 2. Target distribution
print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\nFailure Percentage:")
print(
    df["Machine failure"]
    .value_counts(normalize=True)
    .mul(100)
)

# 3. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Sensor columns
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# 4. Machine failure distribution graph
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")

plt.savefig(
    REPORT_DIR / "failure_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 5. Sensor data distribution
df[sensor_columns].hist(
    figsize=(12, 9),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution of Machine Sensor Readings")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sensor_distributions.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 6. Sensor readings compared with machine failure
fig, axes = plt.subplots(3, 2, figsize=(13, 13))

for ax, column in zip(axes.flat, sensor_columns):
    sns.boxplot(
        data=df,
        x="Machine failure",
        y=column,
        ax=ax
    )

    ax.set_title(f"{column} vs Machine Failure")

# Remove unused subplot
axes.flat[-1].set_visible(False)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sensor_failure_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 7. Correlation heatmap
# Use actual sensor measurements and target.
# Exclude failure-mode flags to avoid label leakage.
corr_columns = sensor_columns + ["Machine failure"]

plt.figure(figsize=(10, 7))

sns.heatmap(
    df[corr_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor and Machine Failure Correlation")

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 8. Failure rate by product type
failure_by_type = (
    df.groupby("Type")["Machine failure"]
    .mean()
    .mul(100)
)

print("\nFailure Rate by Product Type (%):")
print(failure_by_type)

plt.figure(figsize=(7, 5))

sns.barplot(
    x=failure_by_type.index,
    y=failure_by_type.values
)

plt.title("Machine Failure Rate by Product Type")
plt.xlabel("Product Type")
plt.ylabel("Failure Rate (%)")

plt.savefig(
    REPORT_DIR / "failure_by_type.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print(f"Graphs saved in: {REPORT_DIR}")
