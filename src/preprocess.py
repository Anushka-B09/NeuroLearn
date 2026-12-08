
# ============================================================
# PROJECT: AI-Based Attention-Aware Personalized Tutoring System
# FILE: preprocess.py
# PURPOSE: Data preprocessing and student-level splitting
# ============================================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

RANDOM_STATE = 42

project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "raw" / "tutoring_dataset.csv"

processed_dir = project_root / "data" / "processed"

models_dir = project_root / "models"

processed_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv(data_path)

print("\nDataset loaded successfully!")
print("Original Shape:", df.shape)

# ------------------------------------------------------------
# 3. DEFINE FEATURES AND TARGET
# ------------------------------------------------------------

target_column = "attention_state"

group_column = "student_id"

numerical_features = [
    "study_duration",
    "response_time",
    "quiz_accuracy",
    "consecutive_wrong",
    "inactivity_time",
    "hint_usage",
    "interaction_count",
    "previous_performance"
]

categorical_features = [
    "topic_difficulty",
    "learning_mode"
]

feature_columns = numerical_features + categorical_features

X = df[feature_columns].copy()

y = df[target_column].copy()

groups = df[group_column].copy()

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# ------------------------------------------------------------
# 4. GROUP-AWARE TRAIN-TEST SPLIT
# ------------------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

train_groups = groups.iloc[train_indices]
test_groups = groups.iloc[test_indices]

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print("\nTraining Students:", train_groups.nunique())
print("Testing Students:", test_groups.nunique())

# ------------------------------------------------------------
# 5. VERIFY GROUP SEPARATION
# ------------------------------------------------------------

overlap = set(train_groups).intersection(set(test_groups))

assert len(overlap) == 0, "Data leakage detected!"

print("\nGroup Separation Verified!")
print("Overlapping Students:", len(overlap))

# ------------------------------------------------------------
# 6. CREATE PREPROCESSING PIPELINE
# ------------------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ------------------------------------------------------------
# 7. FIT ON TRAINING DATA ONLY
# ------------------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing Completed!")

print("Processed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# ------------------------------------------------------------
# 8. SAVE PROCESSED DATA
# ------------------------------------------------------------

# Convert sparse matrices into dense DataFrames
feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    columns=feature_names,
    index=X_test.index
)

# Save training and testing features
X_train_df.to_csv(
    processed_dir / "X_train.csv",
    index=False
)

X_test_df.to_csv(
    processed_dir / "X_test.csv",
    index=False
)

# Save target variables
y_train.to_csv(
    processed_dir / "y_train.csv",
    index=False,
    header=["attention_state"]
)

y_test.to_csv(
    processed_dir / "y_test.csv",
    index=False,
    header=["attention_state"]
)

# Save student IDs for group-aware cross-validation
train_groups.to_csv(
    processed_dir / "groups_train.csv",
    index=False,
    header=["student_id"]
)

test_groups.to_csv(
    processed_dir / "groups_test.csv",
    index=False,
    header=["student_id"]
)

print("\nStudent group IDs saved successfully!")


# Save fitted preprocessing pipeline
joblib.dump(
    preprocessor,
    models_dir / "preprocessor.pkl"
)

# Save feature configuration
joblib.dump(
    {
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "feature_columns": feature_columns,
        "target_column": target_column
    },
    models_dir / "feature_config.pkl"
)

# ------------------------------------------------------------
# 9. DISPLAY TARGET DISTRIBUTION
# ------------------------------------------------------------

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

# ------------------------------------------------------------
# 10. FINAL VALIDATION
# ------------------------------------------------------------

assert X_train_processed.shape[0] == len(y_train)
assert X_test_processed.shape[0] == len(y_test)
assert len(overlap) == 0

print("\n" + "=" * 55)
print("     PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nProcessed files saved in:", processed_dir)
print("Preprocessor saved in:", models_dir)

print("\n")
