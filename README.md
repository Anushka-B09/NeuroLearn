# NeuroLearn: Attention-Aware Personalized Tutoring System

**A Machine Learning-Based Approach to Adaptive and Personalized Digital Learning**

NeuroLearn is an attention-aware personalized tutoring prototype that uses machine learning to analyze student learning behaviour, predict attention states, and generate adaptive learning recommendations.

The system integrates behavioural data analysis, attention-state classification, a hybrid recommendation engine, adaptive learning-plan generation, and interactive assessment into a unified Streamlit application.

The objective is to explore how predictive modelling and behavioural analytics can support differentiated learning experiences rather than relying on a static instructional approach.

---

## 1. Project Overview

Conventional digital learning platforms often deliver similar content and learning activities to all students, overlooking differences in engagement, learning pace, and academic performance.

NeuroLearn addresses this challenge through a behaviour-aware tutoring framework. It analyses student-session information to predict one of three attention states:

- **Focused:** Indicates behavioural patterns associated with active engagement and stronger performance.
- **Distracted:** Indicates behavioural patterns associated with reduced engagement or inactivity.
- **Struggling:** Indicates behavioural patterns associated with learning difficulties or repeated incorrect responses.

Based on the predicted state and academic indicators, the system generates personalized learning recommendations and adapts the suggested learning activity.

## 2. Key Features

| Feature | Description |
|---|---|
| Attention-State Classification | Predicts Focused, Distracted, or Struggling states using machine learning |
| Comparative Model Evaluation | Evaluates Logistic Regression, Random Forest, and XGBoost |
| Hybrid Recommendation Engine | Combines predicted attention states with behavioural and academic indicators |
| Adaptive Learning Plans | Generates personalized activities, learning steps, and difficulty levels |
| Interactive Assessment | Provides topic-based quizzes with automatic evaluation |
| Adaptive Quiz Difficulty | Recommends subsequent difficulty based on quiz performance |
| Student Progress Analytics | Tracks quiz scores, performance trends, and learning history |
| Interactive Dashboard | Integrates system functionality through a Streamlit interface |

## 3. System Architecture

The application follows a modular pipeline connecting student behavioural information to personalized learning recommendations.

```mermaid
flowchart TD
    A["Student Learning Behaviour"] --> B["Data Preprocessing"]
    B --> C["Attention Classification Model"]
    C --> D["Predicted Attention State"]
    D --> E["Hybrid Recommendation Engine"]
    E --> F["Adaptive Learning Plan"]
    F --> G["Personalized Learning Activity"]
    G --> H["Interactive Quiz"]
    H --> I["Performance Analytics"]
    I --> J["Student Progress Dashboard"]
```

## 4. Dataset Description

The project uses a simulated tutoring dataset designed to represent student behaviour across learning sessions.

| Dataset Attribute | Value |
|---|---:|
| Number of Students | 500 |
| Sessions per Student | 10 |
| Total Records | 5,000 |
| Number of Columns | 13 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Target Classes | 3 |

### Input Features

The classification model uses behavioural and academic indicators:

| Feature | Description |
|---|---|
| Study Duration | Time spent studying |
| Response Time | Time taken to respond to questions |
| Quiz Accuracy | Student's quiz performance |
| Consecutive Wrong | Number of consecutive incorrect answers |
| Inactivity Time | Duration of inactivity |
| Hint Usage | Number of hints used |
| Interaction Count | Number of learning interactions |
| Previous Performance | Previous academic performance |
| Topic Difficulty | Difficulty of the learning topic |
| Learning Mode | Mode of learning activity |

Student and session identifiers are excluded from the model inputs.

### Attention-State Distribution

| Attention State | Records | Distribution |
|---|---:|---:|
| Focused | 2,277 | 45.54% |
| Distracted | 1,486 | 29.72% |
| Struggling | 1,237 | 24.74% |

## 5. Data Preprocessing and Validation

The preprocessing pipeline includes:

- Numerical missing-value imputation using the median.
- Categorical missing-value imputation using the most frequent value.
- Numerical feature standardization using StandardScaler.
- Categorical feature transformation using OneHotEncoder.
- Exclusion of student and session identifiers to prevent identifier-based learning.

### Student-Wise Data Splitting

To reduce student-level data leakage, the dataset was divided using GroupShuffleSplit.

| Dataset | Records | Students |
|---|---:|---:|
| Training | 4,000 | 400 |
| Testing | 1,000 | 100 |
| Total | 5,000 | 500 |

No student appears in both the training and test sets.

A five-fold StratifiedGroupKFold strategy was also used for model comparison.

## 6. Machine Learning Methodology

Three classification algorithms were implemented and evaluated.

**Logistic Regression**

Used as a linear classification baseline with balanced class weights.

**Random Forest**

An ensemble learning approach that combines multiple decision trees to capture nonlinear relationships.

**XGBoost**

A gradient-boosting algorithm used to evaluate the effectiveness of boosted decision-tree models.

### Cross-Validation Results

Models were compared using five-fold grouped cross-validation.

| Model | CV Accuracy | Accuracy Std | Macro F1 | Macro F1 Std |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **98.95%** | 0.003674 | **98.77%** | 0.004268 |
| XGBoost | 98.83% | 0.004650 | 98.63% | 0.005482 |
| Random Forest | 98.68% | 0.004228 | 98.45% | 0.004814 |

Logistic Regression achieved the highest cross-validation accuracy and macro F1-score and was selected as the final model.

## 7. Final Model Evaluation

The selected Logistic Regression model was evaluated on the held-out test dataset containing 1,000 records from 100 previously unseen students.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **99.20%** |
| Macro Precision | **99.07%** |
| Macro Recall | **99.02%** |
| Macro F1-score | **99.05%** |

The model correctly classified 992 out of 1,000 test records.

### Evaluation Artifacts

The following evaluation outputs are generated and stored in the repository:

- `model_comparison_group_cv.csv`
- `final_test_metrics.csv`
- `classification_report.csv`
- `confusion_matrix.png`
- `test_predictions.csv`

Location: `outputs/evaluation/`

## 8. Hybrid Recommendation Engine

The recommendation engine combines the predicted attention state with individual student performance indicators to determine suitable learning strategies.

| Predicted State | Recommendation Strategy |
|---|---|
| Focused | Advanced concepts, increased difficulty, and challenging quizzes |
| Distracted | Short learning segments, interactive activities, and breaks |
| Struggling | Guided explanations, foundational concepts, and step-by-step practice |

Additional conditions such as quiz accuracy, inactivity time, consecutive incorrect answers, hint usage, and topic difficulty influence the recommendations.

## 9. Adaptive Learning Plan Generation

The adaptive tutoring module converts prediction and recommendation outputs into structured learning plans.

Each generated plan includes:

- Predicted attention state
- Model prediction probability
- Recommended learning activity
- Learning mode
- Suggested difficulty
- Estimated duration
- Learning objectives
- Sequential learning steps
- Recommendations and success criteria

The learning strategy changes according to the predicted state.

## 10. Interactive Quiz and Learning Analytics

The quiz module provides assessments across three subject areas:

- Python
- Machine Learning
- Data Structures

### Implemented Capabilities

- Topic-based question selection
- Difficulty-based quiz generation
- Automatic answer evaluation
- Explanations and answer review
- Performance-based difficulty recommendations
- Quiz-result storage
- Student-wise quiz analytics
- Topic-wise and difficulty-wise performance analysis

The current implementation contains a predefined question bank of 15 multiple-choice questions.

## 11. Streamlit Application

The application provides five functional dashboard sections.

| Dashboard Section | Functionality |
|---|---|
| Overview | Displays system metrics and attention-state distribution |
| Analyze Student | Predicts attention state and generates personalized learning recommendations |
| Session History | Displays historical student-session records |
| Student Progress | Tracks quiz performance, attention trends, and learning analytics |
| Practice Quiz | Provides interactive assessments and adaptive difficulty recommendations |

## 12. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib |
| Application Development | Streamlit |
| Model Serialization | Joblib |
| Development Environment | VS Code, Jupyter Notebook, Miniconda |
| Version Control | Git and GitHub |

## 13. Project Structure

```text
NeuroLearn/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── tutoring_dataset.csv
│   └── processed/
│
├── models/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   ├── label_mapping.pkl
│   ├── feature_config.pkl
│   └── best_model_name.txt
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict_attention.py
│   ├── recommendation_engine.py
│   ├── adaptive_tutor.py
│   └── quiz_engine.py
│
├── outputs/
│   └── evaluation/
│       ├── model_comparison_group_cv.csv
│       ├── final_test_metrics.csv
│       ├── classification_report.csv
│       ├── confusion_matrix.png
│       └── test_predictions.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure presents the principal project files. Additional generated files may be present.*

## 14. Installation and Execution

### Prerequisites

- Python 3.11
- Conda or a Python virtual environment
- Git

### Step 1: Clone the Repository

```bash
git clone https://https://github.com/Anushka-B09/NeuroLearn
cd NeuroLearn
```

### Step 2: Create and Activate the Environment

```bash
conda create -n attention_tutor python=3.11 -y
conda activate attention_tutor
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app/app.py
```

The application will be available at the local URL displayed in the terminal.

### Step 5: Reproduce Model Training (Optional)

To regenerate the preprocessing outputs and train the classification models:

```bash
python src/preprocess.py
python src/train_model.py
```

Ensure the raw dataset and required project directories are available before running the scripts.

## 15. Limitations

The current implementation is a prototype evaluated using simulated student behaviour.

- The dataset is synthetically generated and does not represent real classroom observations.
- Attention labels are generated using predefined behavioural patterns.
- The model has not been validated on real-world student interaction data.
- The system does not currently use webcam-based gaze tracking or physiological signals.
- The question bank and available learning content are limited.
- Generalization to different students, institutions, and learning environments remains to be investigated.

Consequently, the reported evaluation metrics should be interpreted strictly as performance on the simulated benchmark, not as evidence of real-world attention detection accuracy.

## 16. Future Scope

Potential extensions include:

- Integration of real-world student interaction datasets.
- Temporal modelling to capture attention changes across learning sessions.
- Multimodal attention estimation using additional behavioural signals, subject to appropriate consent and privacy safeguards.
- Reinforcement learning for optimizing personalized recommendation strategies.
- Expansion of the question bank and subject coverage.
- Cloud deployment for broader accessibility.
- Longitudinal evaluation of learning outcomes and recommendation effectiveness.

## 17. Conclusion

NeuroLearn demonstrates a modular approach to integrating machine learning-based attention classification with adaptive tutoring and personalized learning recommendations.

By combining behavioural analysis, predictive modelling, recommendation logic, adaptive learning plans, and interactive assessments, the project explores how intelligent educational applications can move beyond static learning experiences.

The current prototype establishes a technical foundation for further research into behaviour-aware personalized learning systems. Validation using real student data remains a necessary next step.

---

## Author

**[Anushka Bhargav]**

Artificial Intelligence | Machine Learning | Data Science

GitHub: [https://https://github.com/Anushka-B09/NeuroLearn](https://github.com/Anushka-B09)

---

*NeuroLearn — Exploring the intersection of machine learning and personalized education.*

## Application Screenshots

### Dashboard Overview
![Overview](screenshots/overview.png)

### Student Analysis
![Student Analysis](screenshots/analyze_student.png)

### Student Analysis Details
![Analysis Details](screenshots/analyze_student_details.png)

### Practice Quiz
![Practice Quiz](screenshots/practice_quiz.png)

### Session History
![Session History](screenshots/session_history.png)

### Student Progress
![Student Progress](screenshots/student_progress.png)