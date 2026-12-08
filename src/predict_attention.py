
# ============================================================
# PROJECT: AI-Based Attention-Aware Personalized Tutoring
# FILE: predict_attention.py
# PURPOSE: Predict student attention state
# ============================================================

import pandas as pd
import joblib

from pathlib import Path

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

# ------------------------------------------------------------
# 2. LOAD SAVED MODELS
# ------------------------------------------------------------

preprocessor = joblib.load(
    MODELS_DIR / "preprocessor.pkl"
)

model = joblib.load(
    MODELS_DIR / "best_model.pkl"
)

label_mapping = joblib.load(
    MODELS_DIR / "label_mapping.pkl"
)

# Reverse label mapping
reverse_mapping = {
    value: key
    for key, value in label_mapping.items()
}

# ------------------------------------------------------------
# 3. PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_attention(student_data):

    """
    Predict the attention state of a student.

    Parameters:
        student_data (dict): Learning-session features.

    Returns:
        dict: Predicted attention state,
              model-predicted class probability,
              and probabilities for all classes.
    """

    # Convert input dictionary into DataFrame
    input_df = pd.DataFrame([student_data])

    # Apply saved preprocessing pipeline
    processed_data = preprocessor.transform(input_df)

    # Restore feature names to avoid sklearn warning
    feature_names = preprocessor.get_feature_names_out()

    processed_df = pd.DataFrame(
        processed_data,
        columns=feature_names
    )

    # Predict attention state
    prediction = model.predict(processed_df)[0]

    # Calculate class probabilities
    probabilities = model.predict_proba(processed_df)[0]

    # Convert numerical prediction into class label
    predicted_state = reverse_mapping[int(prediction)]

    # Prepare probabilities for all classes
    probability_results = {
        reverse_mapping[index]: round(
            float(probability) * 100, 2
        )
        for index, probability in enumerate(probabilities)
    }

    # Probability assigned to predicted class
    predicted_probability = round(
        float(max(probabilities)) * 100, 2
    )

    return {
        "attention_state": predicted_state,
        "confidence": predicted_probability,
        "class_probabilities": probability_results
    }


# ------------------------------------------------------------
# 4. TEST WITH SAMPLE STUDENT DATA
# ------------------------------------------------------------

if __name__ == "__main__":

    sample_student = {

        "study_duration": 30,

        "response_time": 12,

        "quiz_accuracy": 85,

        "consecutive_wrong": 0,

        "inactivity_time": 5,

        "hint_usage": 1,

        "interaction_count": 25,

        "previous_performance": 80,

        "topic_difficulty": "Medium",

        "learning_mode": "Video"
    }

    # Generate prediction
    result = predict_attention(sample_student)

    # Display results
    print("\n" + "=" * 50)
    print("       STUDENT ATTENTION PREDICTION")
    print("=" * 50)

    print(
        "\nPredicted Attention State:",
        result["attention_state"]
    )

    print(
        "Model-Predicted Probability:",
        str(result["confidence"]) + "%"
    )

    print("\nClass Probabilities:")

    for state, probability in result[
        "class_probabilities"
    ].items():

        print(f"{state}: {probability}%")

    print("\n" + "=" * 50)

    print("PREDICTION COMPLETED SUCCESSFULLY")

    print("=" * 50)
