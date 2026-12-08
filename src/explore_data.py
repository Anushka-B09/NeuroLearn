
# ============================================================
# PROJECT: AI-Based Attention-Aware Personalized Tutoring System
# FILE: explore_data.py
# PURPOSE: Exploratory Data Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "raw" / "tutoring_dataset.csv"

output_dir = project_root / "outputs" / "evaluation"

output_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv(data_path)

print("\n" + "=" * 60)
print("       EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

# ------------------------------------------------------------
# 3. BASIC DATA ANALYSIS
# ------------------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nUnique Students:", df["student_id"].nunique())

print("\nSessions per Student:")
print(df.groupby("student_id").size().describe())

print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------------------------
# 4. ATTENTION STATE DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.countplot(
    data=df,
    x="attention_state",
    hue="attention_state",
    order=["Focused", "Distracted", "Struggling"],
    palette="Set2",
    legend=False
)

plt.title("Distribution of Student Attention States",
          fontsize=15, fontweight="bold")

plt.xlabel("Attention State")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    output_dir / "01_attention_distribution.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 5. QUIZ ACCURACY BY ATTENTION STATE
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="attention_state",
    y="quiz_accuracy",
    hue="attention_state",
    order=["Focused", "Distracted", "Struggling"],
    palette="Set2",
    legend=False
)

plt.title("Quiz Accuracy Across Attention States",
          fontsize=15, fontweight="bold")

plt.xlabel("Attention State")
plt.ylabel("Quiz Accuracy (%)")

plt.tight_layout()

plt.savefig(
    output_dir / "02_quiz_accuracy.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 6. RESPONSE TIME BY ATTENTION STATE
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="attention_state",
    y="response_time",
    hue="attention_state",
    order=["Focused", "Distracted", "Struggling"],
    palette="Set2",
    legend=False
)

plt.title("Response Time Across Attention States",
          fontsize=15, fontweight="bold")

plt.xlabel("Attention State")
plt.ylabel("Response Time (seconds)")

plt.tight_layout()

plt.savefig(
    output_dir / "03_response_time.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 7. INACTIVITY TIME ANALYSIS
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="attention_state",
    y="inactivity_time",
    hue="attention_state",
    order=["Focused", "Distracted", "Struggling"],
    palette="Set2",
    legend=False
)

plt.title("Inactivity Time Across Attention States",
          fontsize=15, fontweight="bold")

plt.xlabel("Attention State")
plt.ylabel("Inactivity Time (seconds)")

plt.tight_layout()

plt.savefig(
    output_dir / "04_inactivity_time.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 8. CORRELATION HEATMAP
# ------------------------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

# Remove identifier-like columns if present
numeric_df = numeric_df.drop(
    columns=["session_id"],
    errors="ignore"
)

correlation_matrix = numeric_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    square=True
)

plt.title("Correlation Heatmap of Numerical Features",
          fontsize=15, fontweight="bold")

plt.tight_layout()

plt.savefig(
    output_dir / "05_correlation_heatmap.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 9. FEATURE DISTRIBUTION ANALYSIS
# ------------------------------------------------------------

features = [
    "study_duration",
    "response_time",
    "quiz_accuracy",
    "inactivity_time",
    "hint_usage",
    "interaction_count"
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.flatten()

for i, feature in enumerate(features):

    sns.histplot(
        data=df,
        x=feature,
        kde=True,
        ax=axes[i],
        color="steelblue"
    )

    axes[i].set_title(
        f"Distribution of {feature.replace('_', ' ').title()}"
    )

    axes[i].set_xlabel(feature.replace("_", " ").title())

plt.suptitle(
    "Distribution of Student Behavioural Features",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output_dir / "06_feature_distributions.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 10. ATTENTION STATE FEATURE SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("     FEATURE MEANS BY ATTENTION STATE")
print("=" * 60)

summary = df.groupby("attention_state")[
    [
        "study_duration",
        "response_time",
        "quiz_accuracy",
        "consecutive_wrong",
        "inactivity_time",
        "hint_usage",
        "interaction_count",
        "previous_performance"
    ]
].mean().round(2)

print(summary)

summary.to_csv(
    output_dir / "attention_state_summary.csv"
)

# ------------------------------------------------------------
# 11. CATEGORICAL FEATURE ANALYSIS
# ------------------------------------------------------------

print("\nTopic Difficulty Distribution:")
print(df["topic_difficulty"].value_counts())

print("\nLearning Mode Distribution:")
print(df["learning_mode"].value_counts())

print("\nAttention State by Learning Mode:")
print(
    pd.crosstab(
        df["learning_mode"],
        df["attention_state"],
        normalize="index"
    ).round(3) * 100
)

# ------------------------------------------------------------
# 12. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("       EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nVisualizations saved in:")
print(output_dir)

print("\nGenerated Files:")

for file in sorted(output_dir.iterdir()):
    if file.is_file():
        print("-", file.name)

print("\n" + "=" * 60)
