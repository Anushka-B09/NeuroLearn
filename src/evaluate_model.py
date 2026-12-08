import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

processed_dir = project_root / "data" / "processed"
models_dir = project_root / "models"
evaluation_dir = project_root / "outputs" / "evaluation"

evaluation_dir.mkdir(parents=True, exist_ok=True)

label_mapping = {
    "Distracted": 0,
    "Focused": 1,
    "Struggling": 2
}

reverse_mapping = {
    value: key for key, value in label_mapping.items()
}

class_names = [
    "Distracted",
    "Focused",
    "Struggling"
]

# ------------------------------------------------------------
# 2. LOAD MODEL AND TEST DATA
# ------------------------------------------------------------

print("\nLoading best model...")

model = joblib.load(
    models_dir / "best_model.pkl"
)

with open(models_dir / "best_model_name.txt", "r") as file:
    model_name = file.read().strip()

X_test = pd.read_csv(
    processed_dir / "X_test.csv"
)

y_test = pd.read_csv(
    processed_dir / "y_test.csv"
)["attention_state"]

groups_test = pd.read_csv(
    processed_dir / "groups_test.csv"
)["student_id"]

y_test_encoded = y_test.map(
    label_mapping
).astype(int)

print("Model:", model_name)
print("Test Shape:", X_test.shape)
print("Test Students:", groups_test.nunique())

# ------------------------------------------------------------
# 3. GENERATE PREDICTIONS
# ------------------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

y_pred_labels = pd.Series(y_pred).map(
    reverse_mapping
)

# Predicted class probabilities
y_prob = model.predict_proba(X_test)

# ------------------------------------------------------------
# 4. CALCULATE PERFORMANCE METRICS
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_test_encoded,
    y_pred
)

precision = precision_score(
    y_test_encoded,
    y_pred,
    average="macro"
)

recall = recall_score(
    y_test_encoded,
    y_pred,
    average="macro"
)

macro_f1 = f1_score(
    y_test_encoded,
    y_pred,
    average="macro"
)

print("\n" + "=" * 60)
print(" FINAL TEST SET PERFORMANCE")
print("=" * 60)

print(f"Model: {model_name}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")

# ------------------------------------------------------------
# 5. CLASSIFICATION REPORT
# ------------------------------------------------------------

report = classification_report(
    y_test_encoded,
    y_pred,
    labels=[0, 1, 2],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test_encoded,
        y_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    )
)

report_df.to_csv(
    evaluation_dir / "classification_report.csv"
)

# ------------------------------------------------------------
# 6. CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_test_encoded,
    y_pred,
    labels=[0, 1, 2]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix - Attention State Prediction")
plt.xlabel("Predicted Attention State")
plt.ylabel("Actual Attention State")

plt.tight_layout()

plt.savefig(
    evaluation_dir / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nConfusion matrix saved!")

# ------------------------------------------------------------
# 7. SAVE OVERALL METRICS
# ------------------------------------------------------------

metrics_df = pd.DataFrame([{
    "Model": model_name,
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": macro_f1
}])

metrics_df.to_csv(
    evaluation_dir / "final_test_metrics.csv",
    index=False
)

# ------------------------------------------------------------
# 8. SAVE PREDICTIONS
# ------------------------------------------------------------

predictions_df = pd.DataFrame({
    "student_id": groups_test,
    "actual_attention_state": y_test,
    "predicted_attention_state": y_pred_labels
})

for index, class_name in enumerate(class_names):
    predictions_df[
        f"probability_{class_name.lower()}"
    ] = y_prob[:, label_mapping[class_name]]

predictions_df["correct_prediction"] = (
    predictions_df["actual_attention_state"]
    == predictions_df["predicted_attention_state"]
)

predictions_df.to_csv(
    evaluation_dir / "test_predictions.csv",
    index=False
)

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print(" FINAL EVALUATION COMPLETED")
print("=" * 60)

print("\nEvaluation files saved:")

print("- final_test_metrics.csv")
print("- classification_report.csv")
print("- confusion_matrix.png")
print("- test_predictions.csv")

print("\nEvaluation directory:")
print(evaluation_dir)

print("\n")
