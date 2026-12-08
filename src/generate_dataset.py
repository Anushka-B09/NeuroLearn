import numpy as np
import pandas as pd
from pathlib import Path

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

RANDOM_SEED = 42
NUM_STUDENTS = 500
SESSIONS_PER_STUDENT = 10

TOTAL_RECORDS = NUM_STUDENTS * SESSIONS_PER_STUDENT

np.random.seed(RANDOM_SEED)

# ------------------------------------------------------------
# 2. STUDENT AND SESSION IDENTIFIERS
# ------------------------------------------------------------

student_ids = np.repeat(
    [f"STU_{i:04d}" for i in range(1, NUM_STUDENTS + 1)],
    SESSIONS_PER_STUDENT
)

session_ids = [
    f"SES_{i:05d}" for i in range(1, TOTAL_RECORDS + 1)
]

# ------------------------------------------------------------
# 3. GENERATE ATTENTION STATES
# ------------------------------------------------------------

attention_states = np.random.choice(
    ["Focused", "Distracted", "Struggling"],
    size=TOTAL_RECORDS,
    p=[0.45, 0.30, 0.25]
)

# ------------------------------------------------------------
# 4. GENERATE STUDENT BEHAVIOURAL FEATURES
# ------------------------------------------------------------

study_duration = []
response_time = []
quiz_accuracy = []
consecutive_wrong = []
inactivity_time = []
hint_usage = []
interaction_count = []
previous_performance = []

for state in attention_states:

    if state == "Focused":

        duration = np.random.normal(35, 9)
        response = np.random.normal(12, 4)
        accuracy = np.random.normal(82, 10)
        wrong = np.random.poisson(0.7)
        inactivity = np.random.normal(35, 15)
        hints = np.random.poisson(1)
        interactions = np.random.normal(24, 5)
        previous = np.random.normal(78, 12)

    elif state == "Distracted":

        duration = np.random.normal(25, 10)
        response = np.random.normal(28, 10)
        accuracy = np.random.normal(55, 15)
        wrong = np.random.poisson(1.5)
        inactivity = np.random.normal(160, 45)
        hints = np.random.poisson(1.5)
        interactions = np.random.normal(11, 4)
        previous = np.random.normal(68, 15)

    else:  # Struggling

        duration = np.random.normal(42, 12)
        response = np.random.normal(24, 8)
        accuracy = np.random.normal(38, 12)
        wrong = np.random.poisson(3)
        inactivity = np.random.normal(65, 25)
        hints = np.random.poisson(4)
        interactions = np.random.normal(19, 6)
        previous = np.random.normal(52, 15)

    # Store generated values
    study_duration.append(duration)
    response_time.append(response)
    quiz_accuracy.append(accuracy)
    consecutive_wrong.append(wrong)
    inactivity_time.append(inactivity)
    hint_usage.append(hints)
    interaction_count.append(interactions)
    previous_performance.append(previous)


# ------------------------------------------------------------
# 5. CLEAN AND BOUND NUMERICAL VALUES
# ------------------------------------------------------------

study_duration = np.clip(study_duration, 5, 90)

response_time = np.clip(response_time, 2, 90)

quiz_accuracy = np.clip(quiz_accuracy, 0, 100)

consecutive_wrong = np.clip(consecutive_wrong, 0, 10)

inactivity_time = np.clip(inactivity_time, 0, 300)

hint_usage = np.clip(hint_usage, 0, 10)

interaction_count = np.clip(interaction_count, 1, 50)

previous_performance = np.clip(previous_performance, 0, 100)


# ------------------------------------------------------------
# 6. GENERATE CATEGORICAL FEATURES
# ------------------------------------------------------------

topic_difficulty = np.random.choice(
    ["Easy", "Medium", "Hard"],
    size=TOTAL_RECORDS,
    p=[0.30, 0.45, 0.25]
)

learning_mode = np.random.choice(
    ["Video", "Text", "Quiz"],
    size=TOTAL_RECORDS,
    p=[0.40, 0.30, 0.30]
)


# ------------------------------------------------------------
# 7. CREATE DATAFRAME
# ------------------------------------------------------------

data = pd.DataFrame({

    "student_id": student_ids,

    "session_id": session_ids,

    "study_duration": np.round(study_duration, 2),

    "response_time": np.round(response_time, 2),

    "quiz_accuracy": np.round(quiz_accuracy, 2),

    "consecutive_wrong": consecutive_wrong.astype(int),

    "inactivity_time": np.round(inactivity_time, 2),

    "hint_usage": hint_usage.astype(int),

    "interaction_count": np.round(interaction_count).astype(int),

    "previous_performance": np.round(previous_performance, 2),

    "topic_difficulty": topic_difficulty,

    "learning_mode": learning_mode,

    "attention_state": attention_states

})


# ------------------------------------------------------------
# 8. SHUFFLE DATASET
# ------------------------------------------------------------

data = data.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)


# ------------------------------------------------------------
# 9. SAVE DATASET
# ------------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

output_directory = project_root / "data" / "raw"

output_directory.mkdir(parents=True, exist_ok=True)

output_path = output_directory / "tutoring_dataset.csv"

data.to_csv(output_path, index=False)


# ------------------------------------------------------------
# 10. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("   TUTORING DATASET GENERATED SUCCESSFULLY")
print("=" * 55)

print("\nDataset Shape:", data.shape)

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nAttention State Distribution:")
print(data["attention_state"].value_counts())

print("\nAttention State Percentage:")
print(
    data["attention_state"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:", data.duplicated().sum())

print("\nStatistical Summary:")
print(data.describe())

print("\nDataset saved at:")
print(output_path)

print("\n" + "=" * 55)
print("             STEP 2 COMPLETED")
print("=" * 55)
