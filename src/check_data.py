
from pathlib import Path
import pandas as pd

# Locate the dataset
DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "ai4i2020.csv"
)

# Check whether dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}"
    )

# Load the dataset
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print("\n===== DATASET INFORMATION =====")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\n===== DATASET LOADED SUCCESSFULLY! =====")
