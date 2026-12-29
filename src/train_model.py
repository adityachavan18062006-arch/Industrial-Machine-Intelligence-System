import numpy as np

from sklearn.metrics import precision_recall_curve
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. LOAD DATASET
# =====================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

# =====================================
# 3. SELECT FEATURES
# =====================================

target = "Machine failure"

drop_columns = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = df.drop(columns=drop_columns)
y = df[target]

numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_features = ["Type"]

print("\nInput features:")
print(X.columns.tolist())

# =====================================
# 4. SPLIT DATA
# =====================================

# First reserve 20% for final testing.

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining data into training and validation.

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# =====================================
# 5. PREPROCESSING
# =====================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

# =====================================
# 6. DEFINE MODELS
# =====================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

trained_models = {}
results = []

# =====================================
# 7. TRAIN AND VALIDATE
# =====================================

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    accuracy = accuracy_score(y_val, predictions)

    avg_precision = average_precision_score(
        y_val, probabilities
    )

    roc_auc = roc_auc_score(y_val, probabilities)

    print("\nValidation results:")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Average Precision:", round(avg_precision, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": avg_precision,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = pipeline

# =====================================
# 8. COMPARE MODELS
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average Precision",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# =====================================
# 9. SELECT BEST MODEL
# =====================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# =====================================
# 10. OPTIMIZE DECISION THRESHOLD
# =====================================

print("\nOptimizing decision threshold...")

# Use validation data only for threshold selection.
validation_probabilities = best_model.predict_proba(
    X_val
)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_val,
        validation_probabilities
    )
)

target_recall = 0.80

# Find thresholds achieving at least 80% recall.
eligible_indices = np.where(
    recall_values[:-1] >= target_recall
)[0]

if len(eligible_indices) > 0:

    # Among eligible thresholds, maximize precision.
    best_index = eligible_indices[
        np.argmax(precision_values[:-1][eligible_indices])
    ]

    chosen_threshold = float(thresholds[best_index])

    print("Target recall:", target_recall)

else:

    # If target recall cannot be achieved,
    # fall back to the best validation F1 score.
    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1]
            + recall_values[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_values))
    chosen_threshold = float(thresholds[best_index])

    print("Target recall was not achievable.")
    print("Using the best validation F1 threshold.")

print("Selected threshold:", round(chosen_threshold, 4))

# =====================================
# 11. FINAL TEST EVALUATION
# =====================================

test_probabilities = best_model.predict_proba(
    X_test
)[:, 1]

# Apply the selected validation threshold.
test_predictions = (
    test_probabilities >= chosen_threshold
).astype(int)

print("\n========== UPDATED TEST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Precision:",
    round(precision_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "F1 Score:",
    round(f1_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Average Precision:",
    round(average_precision_score(y_test, test_probabilities), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, test_probabilities), 4)
)

print("\nUpdated Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nUpdated Classification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# =====================================
# 12. SAVE MODEL AND THRESHOLD
# =====================================

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

joblib.dump(
    {
        "model": best_model,
        "threshold": chosen_threshold,
        "model_name": best_model_name
    },
    MODEL_DIR / "best_model_bundle.joblib"
)

print("\nModel and decision threshold saved successfully!")

print("\nMODEL TRAINING COMPLETED!")



