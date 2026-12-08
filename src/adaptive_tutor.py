
from recommendation_engine import hybrid_tutor


def create_learning_plan(student_data):
    """
    Uses the hybrid tutoring system to create an adaptive
    learning plan for the student's next learning session.
    """

    # Step 1: Predict attention and generate recommendations
    result = hybrid_tutor(student_data)

    prediction = result["prediction"]
    recommendation = result["recommendation"]

    attention_state = prediction["attention_state"]
    next_mode = recommendation["next_learning_mode"]
    next_difficulty = recommendation["next_topic_difficulty"]

    # Step 2: Prepare a learning plan based on predicted attention
    if attention_state == "Focused":

        activity = "Advanced Concept Quiz"
        duration = 15

        learning_steps = [
            "Briefly revise the previous concept.",
            "Introduce a more challenging concept.",
            "Attempt an advanced-level quiz.",
            "Review incorrect answers and explanations."
        ]

        objective = (
            "Strengthen understanding and gradually "
            "increase the student's learning difficulty."
        )

        success_criteria = (
            "The student should maintain or improve "
            "quiz accuracy on challenging questions."
        )

    elif attention_state == "Distracted":

        activity = "Interactive Engagement Activity"
        duration = 8

        learning_steps = [
            "Suggest a short break if inactivity is high.",
            "Present a short and engaging learning segment.",
            "Introduce an interactive question or activity.",
            "Check whether the student is ready to continue."
        ]

        objective = (
            "Regain engagement through shorter and "
            "more interactive learning activities."
        )

        success_criteria = (
            "The student should resume interaction "
            "and participate in the learning activity."
        )

    elif attention_state == "Struggling":

        activity = "Guided Concept Learning"
        duration = 15

        learning_steps = [
            "Revisit the fundamental concepts.",
            "Explain the topic in smaller steps.",
            "Show a worked example with hints.",
            "Ask the student to solve a similar question.",
            "Provide an easy practice quiz."
        ]

        objective = (
            "Improve conceptual understanding through "
            "guided explanations and gradual practice."
        )

        success_criteria = (
            "The student should demonstrate improved "
            "understanding through practice questions."
        )

    else:

        activity = "General Practice Activity"
        duration = 10

        learning_steps = [
            "Review the previous topic.",
            "Present a short learning activity.",
            "Ask practice questions.",
            "Review the student's responses."
        ]

        objective = "Continue learning with a balanced activity."

        success_criteria = (
            "The student should complete the activity "
            "and demonstrate understanding."
        )

    # Step 3: Combine everything into an adaptive learning plan
    learning_plan = {
        "attention_state": attention_state,
        "model_probability": prediction["confidence"],
        "activity": activity,
        "learning_mode": next_mode,
        "difficulty": next_difficulty,
        "estimated_duration_minutes": duration,
        "objective": objective,
        "learning_steps": learning_steps,
        "recommendations": recommendation["recommendations"],
        "success_criteria": success_criteria
    }

    return learning_plan


# --------------------------------------------------
# TESTING THE ADAPTIVE TUTORING SYSTEM
# --------------------------------------------------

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

        "STUDENT B - DISTRACTED": {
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

        "STUDENT C - STRUGGLING": {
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

    print("\n" + "=" * 70)
    print("       ADAPTIVE PERSONALIZED TUTORING SYSTEM")
    print("=" * 70)

    for profile_name, student_data in test_profiles.items():

        plan = create_learning_plan(student_data)

        print("\n" + "=" * 70)
        print(profile_name)
        print("=" * 70)

        print("\nPredicted Attention:", plan["attention_state"])
        print(
            "Model-Predicted Probability:",
            str(plan["model_probability"]) + "%"
        )

        print("\nADAPTIVE LEARNING PLAN")
        print("-" * 50)

        print("Next Activity:", plan["activity"])
        print("Learning Mode:", plan["learning_mode"])
        print("Difficulty Level:", plan["difficulty"])

        print(
            "Estimated Duration:",
            str(plan["estimated_duration_minutes"]) + " minutes"
        )

        print("\nLearning Objective:")
        print(plan["objective"])

        print("\nLearning Steps:")

        for index, step in enumerate(plan["learning_steps"], start=1):
            print(f"{index}. {step}")

        print("\nSuccess Criteria:")
        print(plan["success_criteria"])

    print("\n" + "=" * 70)
    print("ADAPTIVE TUTORING TESTING COMPLETED")
    print("=" * 70)
