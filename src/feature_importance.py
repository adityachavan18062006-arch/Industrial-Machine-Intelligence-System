
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model_bundle.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Use the same input features used during model training
feature_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[feature_columns]
y = df["Machine failure"]


print("Loading trained model...")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]

print("Model loaded successfully!")
print("Decision threshold:", threshold)


print("\nCalculating permutation feature importance...")

# Use a fixed random state for reproducibility
result = permutation_importance(
    model,
    X,
    y,
    n_repeats=5,
    random_state=42,
    scoring="average_precision",
    n_jobs=-1
)


# Create feature importance table
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": result.importances_mean,
    "Standard Deviation": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))


# Save results
csv_path = REPORT_DIR / "feature_importance.csv"
importance_df.to_csv(csv_path, index=False)


# Create visualization
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    xerr=importance_df["Standard Deviation"]
)

plt.xlabel("Decrease in Average Precision")
plt.ylabel("Sensor Features")

plt.title("Industrial Machine Failure - Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

graph_path = REPORT_DIR / "feature_importance.png"
plt.savefig(graph_path, dpi=300)

plt.close()

print("\nFeature importance analysis completed!")
print("CSV saved at:", csv_path)
print("Graph saved at:", graph_path)
