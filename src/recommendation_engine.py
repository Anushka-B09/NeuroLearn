
# ============================================================
# PROJECT: AI-Based Attention-Aware Personalized Tutoring
# FILE: recommendation_engine.py
# PURPOSE: Hybrid personalized recommendation engine
# ============================================================

from predict_attention import predict_attention


# ------------------------------------------------------------
# 1. RULE-BASED RECOMMENDATION ENGINE
# ------------------------------------------------------------

def generate_recommendation(student_data, attention_state):

    """
    Generate personalized learning recommendations
    using attention state and student behaviour.
    """

    quiz_accuracy = student_data["quiz_accuracy"]

    consecutive_wrong = student_data["consecutive_wrong"]

    inactivity_time = student_data["inactivity_time"]

    interaction_count = student_data["interaction_count"]

    hint_usage = student_data["hint_usage"]

    topic_difficulty = student_data["topic_difficulty"]

    recommendations = []

    # --------------------------------------------------------
    # CASE 1: FOCUSED STUDENT
    # --------------------------------------------------------

    if attention_state == "Focused":

        if quiz_accuracy >= 80:

            recommendations.append(
                "Increase topic difficulty gradually."
            )

            recommendations.append(
                "Provide advanced-level quizzes."
            )

        elif quiz_accuracy >= 50:

            recommendations.append(
                "Continue with the current learning topic."
            )

            recommendations.append(
                "Provide moderate practice exercises."
            )

        else:

            recommendations.append(
                "Reinforce the current concept before advancing."
            )

            recommendations.append(
                "Provide additional practice questions."
            )

        recommendations.append(
            "Maintain the current learning pace."
        )

    # --------------------------------------------------------
    # CASE 2: DISTRACTED STUDENT
    # --------------------------------------------------------

    elif attention_state == "Distracted":

        if inactivity_time >= 15:

            recommendations.append(
                "Suggest taking a short break."
            )

        if interaction_count < 12:

            recommendations.append(
                "Introduce an interactive learning activity."
            )

        if quiz_accuracy < 50:

            recommendations.append(
                "Use short questions to regain engagement."
            )

        recommendations.append(
            "Reduce distractions and present shorter lesson segments."
        )

    # --------------------------------------------------------
    # CASE 3: STRUGGLING STUDENT
    # --------------------------------------------------------

    elif attention_state == "Struggling":

        if consecutive_wrong >= 2:

            recommendations.append(
                "Provide a step-by-step explanation of the concept."
            )

        if hint_usage >= 3:

            recommendations.append(
                "Provide guided examples with additional hints."
            )

        if quiz_accuracy < 50:

            recommendations.append(
                "Revisit the fundamental concepts."
            )

        if topic_difficulty == "Hard":

            recommendations.append(
                "Break the difficult topic into smaller sections."
            )

        recommendations.append(
            "Provide an easy practice quiz before progressing."
        )

    else:

        recommendations.append(
            "Continue with a standard learning activity."
        )

    # --------------------------------------------------------
    # 4. DETERMINE NEXT LEARNING MODE
    # --------------------------------------------------------

    if attention_state == "Focused" and quiz_accuracy >= 80:

        next_learning_mode = "Quiz"

    elif attention_state == "Distracted":

        next_learning_mode = "Interactive Video"

    elif attention_state == "Struggling":

        next_learning_mode = "Text with Guided Examples"

    else:

        next_learning_mode = "Video"

    # --------------------------------------------------------
    # 5. DETERMINE NEXT TOPIC DIFFICULTY
    # --------------------------------------------------------

    if attention_state == "Focused" and quiz_accuracy >= 80:

        next_difficulty = "Hard"

    elif attention_state == "Struggling" or quiz_accuracy < 50:

        next_difficulty = "Easy"

    else:

        next_difficulty = "Medium"

    return {
        "attention_state": attention_state,
        "recommendations": recommendations,
        "next_learning_mode": next_learning_mode,
        "next_topic_difficulty": next_difficulty
    }


# ------------------------------------------------------------
# 6. HYBRID PREDICTION + RECOMMENDATION FUNCTION
# ------------------------------------------------------------

def hybrid_tutor(student_data):

    """
    Combines ML-based attention prediction
    with rule-based personalized recommendations.
    """

    # Step 1: ML prediction
    prediction_result = predict_attention(student_data)

    attention_state = prediction_result["attention_state"]

    # Step 2: Rule-based recommendations
    recommendation_result = generate_recommendation(
        student_data,
        attention_state
    )

    # Step 3: Combine both results
    final_result = {
        "prediction": prediction_result,
        "recommendation": recommendation_result
    }

    return final_result


# ------------------------------------------------------------
# 7. TEST THE HYBRID SYSTEM
# ------------------------------------------------------------


# ------------------------------------------------------------
# 7. TEST THREE DIFFERENT STUDENT PROFILES
# ------------------------------------------------------------

if __name__ == "__main__":

    test_profiles = {

        "STUDENT A - FOCUSED": {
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
        },

        "STUDENT B - POSSIBLY DISTRACTED": {
            "study_duration": 20,
            "response_time": 35,
            "quiz_accuracy": 35,
            "consecutive_wrong": 1,
            "inactivity_time": 25,
            "hint_usage": 0,
            "interaction_count": 5,
            "previous_performance": 65,
            "topic_difficulty": "Medium",
            "learning_mode": "Video"
        },

        "STUDENT C - POSSIBLY STRUGGLING": {
            "study_duration": 50,
            "response_time": 25,
            "quiz_accuracy": 30,
            "consecutive_wrong": 5,
            "inactivity_time": 8,
            "hint_usage": 5,
            "interaction_count": 18,
            "previous_performance": 40,
            "topic_difficulty": "Hard",
            "learning_mode": "Text"
        }
    }

    print("\n" + "=" * 65)
    print("       HYBRID TUTORING SYSTEM - MULTI-PROFILE TEST")
    print("=" * 65)

    for profile_name, student_data in test_profiles.items():

        result = hybrid_tutor(student_data)

        prediction = result["prediction"]
        recommendation = result["recommendation"]

        print(f"\n{profile_name}")
        print("-" * 55)

        print(
            "Predicted Attention:",
            prediction["attention_state"]
        )

        print(
            "Model-Predicted Probability:",
            str(prediction["confidence"]) + "%"
        )

        print("\nRecommendations:")

        for index, item in enumerate(
            recommendation["recommendations"], start=1
        ):
            print(f"{index}. {item}")

        print(
            "\nNext Learning Mode:",
            recommendation["next_learning_mode"]
        )

        print(
            "Next Topic Difficulty:",
            recommendation["next_topic_difficulty"]
        )

    print("\n" + "=" * 65)
    print("MULTI-PROFILE TESTING COMPLETED")
    print("=" * 65)
