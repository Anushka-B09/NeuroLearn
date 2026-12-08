import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score

from xgboost import XGBClassifier

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

RANDOM_STATE = 42

project_root = Path(__file__).resolve().parent.parent

processed_dir = project_root / "data" / "processed"
models_dir = project_root / "models"
evaluation_dir = project_root / "outputs" / "evaluation"

models_dir.mkdir(parents=True, exist_ok=True)
evaluation_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD PROCESSED DATA
# ------------------------------------------------------------

X_train = pd.read_csv(processed_dir / "X_train.csv")
X_test = pd.read_csv(processed_dir / "X_test.csv")

y_train = pd.read_csv(
    processed_dir / "y_train.csv"
)["attention_state"]

y_test = pd.read_csv(
    processed_dir / "y_test.csv"
)["attention_state"]

groups_train = pd.read_csv(
    processed_dir / "groups_train.csv"
)["student_id"]

groups_test = pd.read_csv(
    processed_dir / "groups_test.csv"
)["student_id"]

print("\nDataset loaded successfully!")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ------------------------------------------------------------
# 3. ENCODE TARGET LABELS
# ------------------------------------------------------------

label_mapping = {
    "Distracted": 0,
    "Focused": 1,
    "Struggling": 2
}

y_train_encoded = y_train.map(label_mapping)
y_test_encoded = y_test.map(label_mapping)

assert y_train_encoded.notna().all()
assert y_test_encoded.notna().all()

y_train_encoded = y_train_encoded.astype(int)
y_test_encoded = y_test_encoded.astype(int)

# ------------------------------------------------------------
# 4. VERIFY GROUP ALIGNMENT
# ------------------------------------------------------------

assert len(X_train) == len(y_train_encoded) == len(groups_train)
assert len(X_test) == len(y_test_encoded) == len(groups_test)

assert not set(groups_train).intersection(set(groups_test))

print("\nGroup alignment verified!")
print("Training groups:", groups_train.nunique())
print("Testing groups:", groups_test.nunique())

# ------------------------------------------------------------
# 5. DEFINE MODELS
# ------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=4
    )
}

# ------------------------------------------------------------
# 6. GROUP-AWARE CROSS VALIDATION
# ------------------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": make_scorer(
        f1_score,
        average="macro"
    )
}

results = []

best_model = None
best_model_name = None
best_macro_f1 = -1

print("\n" + "=" * 60)
print(" STARTING GROUP-AWARE MODEL TRAINING")
print("=" * 60)

# ------------------------------------------------------------
# 7. TRAIN AND EVALUATE CANDIDATES
# ------------------------------------------------------------

for name, model in models.items():

    print(f"\nTraining: {name}")

    cv_results = cross_validate(
        model,
        X_train,
        y_train_encoded,
        cv=cv,
        groups=groups_train,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    mean_accuracy = np.mean(
        cv_results["test_accuracy"]
    )

    std_accuracy = np.std(
        cv_results["test_accuracy"]
    )

    mean_macro_f1 = np.mean(
        cv_results["test_macro_f1"]
    )

    std_macro_f1 = np.std(
        cv_results["test_macro_f1"]
    )

    print(f"CV Accuracy: {mean_accuracy:.4f}")
    print(f"CV Macro F1: {mean_macro_f1:.4f}")

    results.append({
        "Model": name,
        "CV Accuracy": mean_accuracy,
        "Accuracy Std": std_accuracy,
        "CV Macro F1": mean_macro_f1,
        "Macro F1 Std": std_macro_f1
    })

    # Fit candidate on complete training data
    model.fit(X_train, y_train_encoded)

    # Save candidate model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        models_dir / filename
    )

    # Select based on macro F1
    if mean_macro_f1 > best_macro_f1:

        best_macro_f1 = mean_macro_f1
        best_model = model
        best_model_name = name

# ------------------------------------------------------------
# 8. MODEL COMPARISON
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV Macro F1",
    ascending=False
)

print("\n" + "=" * 60)
print(" MODEL COMPARISON RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest Model:", best_model_name)

# ------------------------------------------------------------
# 9. SAVE BEST MODEL
# ------------------------------------------------------------

joblib.dump(
    best_model,
    models_dir / "best_model.pkl"
)

joblib.dump(
    label_mapping,
    models_dir / "label_mapping.pkl"
)

with open(
    models_dir / "best_model_name.txt",
    "w"
) as file:
    file.write(best_model_name)

results_df.to_csv(
    evaluation_dir / "model_comparison_group_cv.csv",
    index=False
)

print("\nSaved Models:")
print("- best_model.pkl")
print("- best_model_name.txt")
print("- label_mapping.pkl")
print("- logistic_regression.pkl")
print("- random_forest.pkl")
print("- xgboost.pkl")

print(
    "\nComparison saved at:",
    evaluation_dir / "model_comparison_group_cv.csv"
)

print("\n" + "=" * 60)
print(" GROUP-AWARE MODEL TRAINING COMPLETED")
print("=" * 60)

print("\nHeld-out test set has NOT been evaluated yet.")
