
import os
import random
from datetime import datetime

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "quiz_results.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# QUESTION BANK
# --------------------------------------------------

QUESTION_BANK = [
    # PYTHON

    {
        "id": "PY01",
        "topic": "Python",
        "difficulty": "Easy",
        "question": "Which keyword is used to define a function in Python?",
        "options": ["func", "def", "function", "define"],
        "answer": "def",
        "explanation": "Python uses the def keyword to define a function."
    },
    {
        "id": "PY02",
        "topic": "Python",
        "difficulty": "Easy",
        "question": "Which data type stores True or False values?",
        "options": ["int", "str", "bool", "float"],
        "answer": "bool",
        "explanation": "The bool data type stores Boolean values: True and False."
    },
    {
        "id": "PY03",
        "topic": "Python",
        "difficulty": "Medium",
        "question": "What is the output of len([10, 20, 30])?",
        "options": ["2", "3", "4", "30"],
        "answer": "3",
        "explanation": "The list contains three elements, so len() returns 3."
    },
    {
        "id": "PY04",
        "topic": "Python",
        "difficulty": "Medium",
        "question": "Which Python structure stores key-value pairs?",
        "options": ["List", "Tuple", "Dictionary", "Set"],
        "answer": "Dictionary",
        "explanation": "A dictionary stores data as key-value pairs."
    },
    {
        "id": "PY05",
        "topic": "Python",
        "difficulty": "Hard",
        "question": "What does a list comprehension primarily provide?",
        "options": [
            "A compact way to create lists",
            "A way to define classes",
            "A method to handle exceptions",
            "A way to import modules"
        ],
        "answer": "A compact way to create lists",
        "explanation": "List comprehensions create lists concisely using an expression and an iterable."
    },

    # MACHINE LEARNING

    {
        "id": "ML01",
        "topic": "Machine Learning",
        "difficulty": "Easy",
        "question": "Which type of learning uses labelled training data?",
        "options": [
            "Unsupervised Learning",
            "Supervised Learning",
            "Reinforcement Learning",
            "Random Learning"
        ],
        "answer": "Supervised Learning",
        "explanation": "Supervised learning trains models using input data paired with known labels."
    },
    {
        "id": "ML02",
        "topic": "Machine Learning",
        "difficulty": "Easy",
        "question": "Which task predicts a continuous numerical value?",
        "options": [
            "Classification",
            "Clustering",
            "Regression",
            "Association"
        ],
        "answer": "Regression",
        "explanation": "Regression predicts continuous numerical outputs."
    },
    {
        "id": "ML03",
        "topic": "Machine Learning",
        "difficulty": "Medium",
        "question": "What is overfitting?",
        "options": [
            "The model performs poorly on training data",
            "The model memorizes training patterns and generalizes poorly",
            "The model has too few features",
            "The model always predicts the majority class"
        ],
        "answer": "The model memorizes training patterns and generalizes poorly",
        "explanation": "An overfit model learns training-specific patterns, including noise, and performs poorly on unseen data."
    },
    {
        "id": "ML04",
        "topic": "Machine Learning",
        "difficulty": "Medium",
        "question": "Which metric is the harmonic mean of precision and recall?",
        "options": [
            "Accuracy",
            "F1-score",
            "Mean Squared Error",
            "R-squared"
        ],
        "answer": "F1-score",
        "explanation": "The F1-score is the harmonic mean of precision and recall."
    },
    {
        "id": "ML05",
        "topic": "Machine Learning",
        "difficulty": "Hard",
        "question": "Why is cross-validation used during model development?",
        "options": [
            "To increase the number of features",
            "To estimate performance across different data splits",
            "To remove all training errors",
            "To guarantee perfect test accuracy"
        ],
        "answer": "To estimate performance across different data splits",
        "explanation": "Cross-validation evaluates model performance across multiple data partitions."
    },

    # DATA STRUCTURES

    {
        "id": "DS01",
        "topic": "Data Structures",
        "difficulty": "Easy",
        "question": "Which data structure follows LIFO?",
        "options": ["Queue", "Stack", "Linked List", "Tree"],
        "answer": "Stack",
        "explanation": "A stack follows Last In, First Out."
    },
    {
        "id": "DS02",
        "topic": "Data Structures",
        "difficulty": "Easy",
        "question": "Which data structure follows FIFO?",
        "options": ["Stack", "Tree", "Queue", "Graph"],
        "answer": "Queue",
        "explanation": "A queue follows First In, First Out."
    },
    {
        "id": "DS03",
        "topic": "Data Structures",
        "difficulty": "Medium",
        "question": "What is the time complexity of binary search on a sorted array?",
        "options": ["O(n)", "O(log n)", "O(n²)", "O(1)"],
        "answer": "O(log n)",
        "explanation": "Binary search halves the search interval at each step."
    },
    {
        "id": "DS04",
        "topic": "Data Structures",
        "difficulty": "Medium",
        "question": "Which structure is commonly used for breadth-first search?",
        "options": ["Stack", "Queue", "Heap", "Hash Set"],
        "answer": "Queue",
        "explanation": "Breadth-first search uses a queue to process nodes level by level."
    },
    {
        "id": "DS05",
        "topic": "Data Structures",
        "difficulty": "Hard",
        "question": "In a balanced binary search tree, what is the typical search time complexity?",
        "options": ["O(1)", "O(log n)", "O(n)", "O(n²)"],
        "answer": "O(log n)",
        "explanation": "A balanced binary search tree has logarithmic height, allowing logarithmic search."
    }
]


# --------------------------------------------------
# GET TOPICS AND DIFFICULTIES
# --------------------------------------------------

def get_available_topics():
    return sorted(set(q["topic"] for q in QUESTION_BANK))


def get_available_difficulties():
    return ["Easy", "Medium", "Hard"]


# --------------------------------------------------
# GENERATE QUIZ
# --------------------------------------------------

def generate_quiz(topic, difficulty, number_of_questions=5):

    available = [
        q.copy()
        for q in QUESTION_BANK
        if q["topic"] == topic
        and q["difficulty"] == difficulty
    ]

    if not available:
        raise ValueError("No questions available for this selection.")

    selected = random.sample(
        available,
        min(number_of_questions, len(available))
    )

    random.shuffle(selected)

    return selected


# --------------------------------------------------
# EVALUATE ANSWERS
# --------------------------------------------------

def evaluate_quiz(questions, user_answers):

    correct = 0
    feedback = []

    for question in questions:

        question_id = question["id"]
        selected_answer = user_answers.get(question_id)

        is_correct = selected_answer == question["answer"]

        if is_correct:
            correct += 1

        feedback.append({
            "question": question["question"],
            "selected_answer": selected_answer or "Not answered",
            "correct_answer": question["answer"],
            "is_correct": is_correct,
            "explanation": question["explanation"]
        })

    total = len(questions)

    percentage = round((correct / total) * 100, 2) if total else 0

    return {
        "correct": correct,
        "total": total,
        "percentage": percentage,
        "feedback": feedback
    }


# --------------------------------------------------
# ADAPTIVE DIFFICULTY
# --------------------------------------------------

def get_next_difficulty(score, current_difficulty):

    levels = ["Easy", "Medium", "Hard"]

    current_index = levels.index(current_difficulty)

    if score >= 80:
        next_index = min(current_index + 1, 2)

    elif score < 50:
        next_index = max(current_index - 1, 0)

    else:
        next_index = current_index

    return levels[next_index]


# --------------------------------------------------
# SAVE QUIZ RESULT
# --------------------------------------------------

def save_quiz_result(
    student_id,
    topic,
    difficulty,
    result
):

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "student_id": student_id,
        "topic": topic,
        "difficulty": difficulty,
        "correct_answers": result["correct"],
        "total_questions": result["total"],
        "score_percentage": result["percentage"]
    }

    new_df = pd.DataFrame([record])

    if os.path.exists(RESULTS_FILE):
        old_df = pd.read_csv(RESULTS_FILE)
        new_df = pd.concat(
            [old_df, new_df],
            ignore_index=True
        )

    new_df.to_csv(RESULTS_FILE, index=False)

    return record
