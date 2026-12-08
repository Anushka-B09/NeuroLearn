
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import uuid
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.quiz_engine import (
    get_available_topics,
    generate_quiz,
    evaluate_quiz,
    get_next_difficulty,
    save_quiz_result
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroLearn | Intelligent Tutoring",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS AND MODEL IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
HISTORY_DIR = OUTPUT_DIR
HISTORY_FILE = HISTORY_DIR / "session_history.csv"

HISTORY_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

try:
    from predict_attention import predict_attention
    from adaptive_tutor import create_learning_plan

except Exception as error:
    st.error("Unable to load the trained AI modules.")
    st.exception(error)
    st.stop()


# ============================================================
# 3. SESSION HISTORY STORAGE
# ============================================================

HISTORY_COLUMNS = [
    "session_id",
    "timestamp",
    "student_id",
    "study_duration",
    "response_time",
    "quiz_accuracy",
    "consecutive_wrong",
    "inactivity_time",
    "hint_usage",
    "interaction_count",
    "previous_performance",
    "topic_difficulty",
    "learning_mode",
    "attention_state",
    "predicted_probability",
    "focused_probability",
    "distracted_probability",
    "struggling_probability",
    "recommended_activity",
    "recommended_difficulty",
    "recommended_mode",
    "estimated_duration",
    "recommendations"
]


def load_history():
    """Load saved student sessions."""

    if not HISTORY_FILE.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    try:
        df = pd.read_csv(HISTORY_FILE)

        for column in HISTORY_COLUMNS:
            if column not in df.columns:
                df[column] = None

        return df[HISTORY_COLUMNS]

    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_session(record):
    """Append one completed session to the CSV file."""

    history = load_history()

    new_record = pd.DataFrame([record])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(HISTORY_FILE, index=False)


def get_numeric_history(df, column):
    """Convert a history column into numeric values safely."""

    if column not in df.columns:
        return pd.Series(dtype=float)

    return pd.to_numeric(df[column], errors="coerce")


# ============================================================
# 4. VISUAL THEME
# ============================================================

st.markdown("""
<style>

/* ---------------- GLOBAL ---------------- */

.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, rgba(85, 105, 210, 0.16), transparent 34%),
        radial-gradient(ellipse at 95% 12%, rgba(21, 184, 166, 0.10), transparent 30%),
        linear-gradient(135deg, #0b1020 0%, #10172a 48%, #15132a 100%);
    color: #edf2ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.7rem;
    padding-bottom: 3rem;
}

/* ---------------- SIDEBAR ---------------- */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a30 0%, #17152b 100%);
    border-right: 1px solid rgba(151, 169, 220, 0.16);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

.sidebar-brand {
    font-size: 27px;
    font-weight: 850;
    letter-spacing: -1px;
    background: linear-gradient(90deg, #a5c8ff, #bca8ff, #79e5d3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sidebar-caption {
    color: #a1acc5;
    font-size: 12px;
    line-height: 1.7;
}

/* ---------------- HERO ---------------- */

.hero {
    padding: 29px 31px;
    border-radius: 20px;
    background:
        radial-gradient(circle at 85% 20%, rgba(87, 219, 202, 0.19), transparent 28%),
        linear-gradient(115deg, #253765 0%, #39346f 53%, #175d69 100%);
    border: 1px solid rgba(199, 213, 255, 0.20);
    margin-bottom: 20px;
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.20);
}

.hero-kicker {
    color: #c8d8ff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    color: #ffffff;
    font-size: 36px;
    font-weight: 850;
    letter-spacing: -1.2px;
    line-height: 1.2;
}

.hero-title span {
    color: #9cf0df;
}

.hero-description {
    color: #d5def4;
    font-size: 14px;
    line-height: 1.8;
    max-width: 850px;
    margin-top: 12px;
}

.hero-tag {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 30px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.19);
    color: #ecf4ff;
    font-size: 11px;
    margin-top: 17px;
}

/* ---------------- HEADINGS ---------------- */

.section-heading {
    color: #f0f3ff;
    font-size: 22px;
    font-weight: 780;
    letter-spacing: -0.5px;
    margin: 10px 0 5px 0;
}

.section-subtitle {
    color: #9ba9c4;
    font-size: 13px;
    margin-bottom: 17px;
}

.small-label {
    color: #a8b6d0;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.2px;
}

/* ---------------- CARDS ---------------- */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(29, 43, 72, 0.90), rgba(26, 29, 55, 0.92));
    border: 1px solid rgba(156, 176, 222, 0.19);
    border-radius: 16px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #202f50, #262447);
    padding: 17px;
    border: 1px solid rgba(165, 184, 232, 0.17);
    border-radius: 14px;
    min-height: 112px;
}

div[data-testid="stMetricLabel"] {
    color: #b4c0da;
    font-size: 12px;
}

div[data-testid="stMetricValue"] {
    color: #f6f7ff;
    font-weight: 800;
}

/* ---------------- INPUTS ---------------- */

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #17243d;
    border: 1px solid #465777;
    border-radius: 9px;
}

.stNumberInput label,
.stSelectbox label,
.stSlider label,
.stTextInput label {
    color: #d4def1 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* ---------------- BUTTONS ---------------- */

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(100deg, #5577e8, #8a67d8 55%, #20a99b);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 750;
    transition: all 0.2s ease;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.12);
    transform: translateY(-1px);
    color: white;
    border: none;
}

/* ---------------- TABS ---------------- */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(165, 184, 232, 0.18);
}

.stTabs [data-baseweb="tab"] {
    background: rgba(35, 48, 78, 0.55);
    border-radius: 9px 9px 0 0;
    color: #c0cbe1;
    padding: 11px 18px;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(100deg, #354f8a, #50417f);
    color: white;
}

/* ---------------- RECOMMENDATIONS ---------------- */

.recommendation {
    padding: 15px 18px;
    background: linear-gradient(100deg, #203c61, #292b50);
    border: 1px solid rgba(133, 174, 237, 0.22);
    border-left: 4px solid #65b9e8;
    border-radius: 10px;
    margin-bottom: 10px;
    color: #e3edff;
    font-size: 14px;
    line-height: 1.7;
}

.learning-step {
    background: linear-gradient(100deg, #202e4b, #292744);
    border: 1px solid rgba(156, 176, 222, 0.20);
    padding: 14px 16px;
    border-radius: 11px;
    margin-bottom: 10px;
    color: #e2e9fb;
    font-size: 14px;
}

.step-number {
    display: inline-block;
    background: linear-gradient(100deg, #5279e5, #8866d8);
    padding: 5px 9px;
    border-radius: 7px;
    margin-right: 8px;
    font-size: 11px;
    font-weight: 800;
    color: white;
}

/* ---------------- ALERTS ---------------- */

div[data-testid="stAlert"] {
    border-radius: 11px;
}

/* ---------------- FOOTER ---------------- */

.footer {
    border-top: 1px solid rgba(156, 176, 222, 0.16);
    padding-top: 20px;
    margin-top: 35px;
    text-align: center;
    color: #8290ae;
    font-size: 11px;
    letter-spacing: 0.6px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. PLOTLY THEME
# ============================================================

CHART_COLORS = {
    "Focused": "#53D6A2",
    "Distracted": "#F6C66B",
    "Struggling": "#F17F9B"
}

CHART_TEMPLATE = "plotly_dark"


def style_chart(fig, height=340):
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            color="#cbd5e1",
            size=12
        ),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hoverlabel=dict(
            bgcolor="#202b45",
            bordercolor="#7185b3",
            font_color="white"
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(180,195,225,0.10)",
        zerolinecolor="rgba(180,195,225,0.10)"
    )

    fig.update_yaxes(
        gridcolor="rgba(180,195,225,0.10)",
        zerolinecolor="rgba(180,195,225,0.10)"
    )

    return fig


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">✦ NeuroLearn</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">'
        'A more thoughtful way to learn.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🧠 Intelligence")
    st.caption("Attention prediction and adaptive learning.")

    st.markdown("### 📊 Analytics")
    st.caption("Learning behaviour and session insights.")

    st.markdown("### 📚 Student Progress")
    st.caption("Individual learning journey tracking.")

    st.divider()

    st.markdown("**Attention Categories**")

    st.markdown("🟢 Focused")
    st.markdown("🟡 Distracted")
    st.markdown("🔴 Struggling")

    st.divider()

    st.markdown("**Project Technology**")
    st.caption("Python · Streamlit · Plotly")
    st.caption("Scikit-learn · Adaptive ML")

    st.divider()

    st.caption("NeuroLearn | Academic Prototype")


# ============================================================
# 7. HERO HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">INTELLIGENCE MEETS PERSONALIZED EDUCATION</div>
    <div class="hero-title">
        Learning that <span>understands you.</span>
    </div>
    <div class="hero-description">
        NeuroLearn analyses student learning behaviour, estimates
        attention states and creates adaptive learning experiences.
        Every session helps build a clearer picture of the learning journey.
    </div>
    <div class="hero-tag">✦ AI-POWERED PERSONALIZED TUTORING</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. LOAD SESSION HISTORY
# ============================================================

history = load_history()

if not history.empty:

    history["timestamp"] = pd.to_datetime(
        history["timestamp"],
        errors="coerce"
    )

    for col in [
        "quiz_accuracy",
        "study_duration",
        "predicted_probability",
        "previous_performance",
        "estimated_duration"
    ]:
        history[col] = get_numeric_history(history, col)


# ============================================================
# 9. MAIN APPLICATION TABS
# ============================================================

overview_tab, analyze_tab, history_tab, progress_tab, quiz_tab = st.tabs([
    "🏠 Overview",
    "🧠 Analyze Student",
    "🕘 Session History",
    "📈 Student Progress",
    "📝 Practice Quiz"
])


# ============================================================
# 10. OVERVIEW / ATTENTION ANALYTICS DASHBOARD
# ============================================================

with overview_tab:

    st.markdown(
        '<div class="section-heading">Your Learning Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'An overview of recorded learning sessions and predicted attention.'
        '</div>',
        unsafe_allow_html=True
    )

    if history.empty:

        st.info(
            "Your analytics dashboard is ready. "
            "Analyse your first student session to start building insights."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Total Sessions", "0")

        with c2:
            st.metric("Students Tracked", "0")

        with c3:
            st.metric("Average Quiz Accuracy", "—")

        st.markdown("### ✨ Getting Started")

        st.write(
            "1. Open Analyze Student and enter a student profile."
        )
        st.write(
            "2. Generate an attention prediction and learning plan."
        )
        st.write(
            "3. Visit this dashboard to explore saved analytics."
        )

    else:

        total_sessions = len(history)

        total_students = history["student_id"].nunique()

        avg_accuracy = history["quiz_accuracy"].mean()

        focused_count = (
            history["attention_state"] == "Focused"
        ).sum()

        distracted_count = (
            history["attention_state"] == "Distracted"
        ).sum()

        struggling_count = (
            history["attention_state"] == "Struggling"
        ).sum()

        average_duration = history["study_duration"].mean()

        # TOP METRICS

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:
            st.metric(
                "Total Sessions",
                total_sessions
            )

        with metric2:
            st.metric(
                "Students Tracked",
                total_students
            )

        with metric3:
            st.metric(
                "Average Quiz Accuracy",
                f"{avg_accuracy:.1f}%"
            )

        with metric4:
            st.metric(
                "Average Study Time",
                f"{average_duration:.1f} min"
            )

        st.write("")

        # ATTENTION DISTRIBUTION

        left, right = st.columns(2)

        with left:

            st.markdown("### Attention Distribution")

            attention_df = (
                history["attention_state"]
                .value_counts()
                .rename_axis("attention_state")
                .reset_index(name="sessions")
            )

            fig = px.pie(
                attention_df,
                names="attention_state",
                values="sessions",
                hole=0.64,
                color="attention_state",
                color_discrete_map=CHART_COLORS
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(
                    line=dict(
                        color="#111827",
                        width=3
                    )
                )
            )

            fig = style_chart(fig, 350)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.markdown("### Learning State Summary")

            state_summary = pd.DataFrame({
                "Attention State": [
                    "Focused",
                    "Distracted",
                    "Struggling"
                ],
                "Sessions": [
                    focused_count,
                    distracted_count,
                    struggling_count
                ]
            })

            fig = px.bar(
                state_summary,
                x="Attention State",
                y="Sessions",
                color="Attention State",
                color_discrete_map=CHART_COLORS,
                text="Sessions"
            )

            fig.update_traces(
                textposition="outside",
                marker_line_width=0
            )

            fig = style_chart(fig, 350)

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # SESSION TRENDS

        st.divider()

        st.markdown("### Learning Performance Over Time")

        trend = (
            history.dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .copy()
        )

        if not trend.empty:

            trend["session_number"] = range(1, len(trend) + 1)

            fig = px.line(
                trend,
                x="session_number",
                y="quiz_accuracy",
                color="student_id",
                markers=True,
                hover_data=[
                    "attention_state",
                    "timestamp",
                    "student_id"
                ],
                labels={
                    "session_number": "Recorded Session",
                    "quiz_accuracy": "Quiz Accuracy (%)",
                    "student_id": "Student"
                }
            )

            fig.update_traces(
                line=dict(width=3),
                marker=dict(size=7)
            )

            fig = style_chart(fig, 360)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # STATE COUNTS

        st.markdown("### Attention Insights")

        insight1, insight2, insight3 = st.columns(3)

        with insight1:
            st.metric("Focused Sessions", focused_count)

        with insight2:
            st.metric("Distracted Sessions", distracted_count)

        with insight3:
            st.metric("Struggling Sessions", struggling_count)

        st.caption(
            "These analytics summarize submitted sessions. "
            "They do not establish real-world attention or learning improvement."
        )


# ============================================================
# 11. ANALYZE STUDENT
# ============================================================

with analyze_tab:

    st.markdown(
        '<div class="section-heading">Student Learning Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Enter the current session information to generate a personalized plan.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        with st.form("student_input_form"):

            st.markdown("#### 👤 Student Information")

            student_id = st.text_input(
                "Student ID",
                value="STU-001",
                help="Use the same ID for a student's future sessions."
            ).strip()

            st.divider()

            st.markdown("#### 📊 Learning Behaviour")

            col1, col2, col3 = st.columns(3)

            with col1:

                study_duration = st.number_input(
                    "Study Duration (minutes)",
                    0.0, 300.0, 30.0, 1.0
                )

                response_time = st.number_input(
                    "Response Time (seconds)",
                    0.0, 300.0, 12.0, 1.0
                )

                quiz_accuracy = st.slider(
                    "Quiz Accuracy (%)",
                    0, 100, 85
                )

            with col2:

                consecutive_wrong = st.number_input(
                    "Consecutive Wrong Answers",
                    0, 50, 0, 1
                )

                inactivity_time = st.number_input(
                    "Inactivity Time (minutes)",
                    0.0, 300.0, 5.0, 1.0
                )

                hint_usage = st.number_input(
                    "Number of Hints Used",
                    0, 50, 1, 1
                )

            with col3:

                interaction_count = st.number_input(
                    "Interaction Count",
                    0, 500, 25, 1
                )

                previous_performance = st.slider(
                    "Previous Performance (%)",
                    0, 100, 80
                )

                topic_difficulty = st.selectbox(
                    "Topic Difficulty",
                    ["Easy", "Medium", "Hard"]
                )

            learning_mode = st.selectbox(
                "Current Learning Mode",
                ["Video", "Text", "Quiz"]
            )

            st.divider()

            submitted = st.form_submit_button(
                "✨ Analyse & Generate Learning Plan",
                use_container_width=True
            )

    if submitted:

        if not student_id:
            st.error("Please enter a valid Student ID.")

        else:

            student_data = {
                "study_duration": study_duration,
                "response_time": response_time,
                "quiz_accuracy": quiz_accuracy,
                "consecutive_wrong": consecutive_wrong,
                "inactivity_time": inactivity_time,
                "hint_usage": hint_usage,
                "interaction_count": interaction_count,
                "previous_performance": previous_performance,
                "topic_difficulty": topic_difficulty,
                "learning_mode": learning_mode
            }

            try:

                with st.spinner("🧠 Analysing student behaviour..."):

                    prediction = predict_attention(student_data)

                    plan = create_learning_plan(student_data)

                attention_state = prediction["attention_state"]

                probabilities = prediction["class_probabilities"]

                confidence = float(prediction["confidence"])

                focused_probability = float(
                    probabilities.get("Focused", 0)
                )

                distracted_probability = float(
                    probabilities.get("Distracted", 0)
                )

                struggling_probability = float(
                    probabilities.get("Struggling", 0)
                )

                recommendations = plan["recommendations"]

                # SAVE SESSION

                record = {
                    "session_id": str(uuid.uuid4())[:8].upper(),
                    "timestamp": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "student_id": student_id,
                    **student_data,
                    "attention_state": attention_state,
                    "predicted_probability": confidence,
                    "focused_probability": focused_probability,
                    "distracted_probability": distracted_probability,
                    "struggling_probability": struggling_probability,
                    "recommended_activity": plan["activity"],
                    "recommended_difficulty": plan["difficulty"],
                    "recommended_mode": plan["learning_mode"],
                    "estimated_duration": plan[
                        "estimated_duration_minutes"
                    ],
                    "recommendations": " | ".join(
                        str(item) for item in recommendations
                    )
                }

                save_session(record)

                st.session_state["latest_prediction"] = {
                    "record": record,
                    "plan": plan
                }

                # RESULT

                st.divider()

                st.markdown("### 🧠 Attention Assessment")

                state_config = {
                    "Focused": ("🟢", "#53D6A2"),
                    "Distracted": ("🟡", "#F6C66B"),
                    "Struggling": ("🔴", "#F17F9B")
                }

                emoji, color = state_config.get(
                    attention_state,
                    ("🔵", "#8AB4F8")
                )

                st.markdown(
                    f"""
                    <div class="hero">
                        <div class="hero-kicker">
                            STUDENT {student_id}
                        </div>
                        <div style="font-size:32px;font-weight:850;color:{color};">
                            {emoji} {attention_state}
                        </div>
                        <div class="hero-description">
                            {plan['activity']} · {plan['difficulty']} difficulty
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                m1, m2, m3 = st.columns(3)

                with m1:
                    st.metric(
                        "Model-Predicted Probability",
                        f"{confidence:.2f}%"
                    )

                with m2:
                    st.metric(
                        "Quiz Accuracy",
                        f"{quiz_accuracy}%"
                    )

                with m3:
                    st.metric(
                        "Study Duration",
                        f"{study_duration:.0f} min"
                    )

                st.caption(
                    "Predicted class probability is not a calibrated "
                    "or validated measure of real-world attention."
                )

                # CLASS PROBABILITIES

                st.markdown("### Attention Probability Distribution")

                for label, probability in probabilities.items():

                    st.write(
                        f"**{label}** — {float(probability):.2f}%"
                    )

                    st.progress(
                        min(
                            max(float(probability) / 100, 0.0),
                            1.0
                        )
                    )

                # RECOMMENDATIONS

                st.divider()

                st.markdown("### 💡 Personalized Recommendations")

                for index, recommendation in enumerate(
                    recommendations,
                    start=1
                ):

                    st.markdown(
                        f"""
                        <div class="recommendation">
                            <b>Suggestion {index}</b><br>
                            {recommendation}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # LEARNING PLAN

                st.markdown("### 📚 Adaptive Learning Plan")

                p1, p2, p3 = st.columns(3)

                with p1:
                    st.metric("Activity", plan["activity"])

                with p2:
                    st.metric("Difficulty", plan["difficulty"])

                with p3:
                    st.metric(
                        "Duration",
                        f"{plan['estimated_duration_minutes']} min"
                    )

                st.info(
                    f"**Recommended Mode:** {plan['learning_mode']}"
                )

                st.markdown("#### 🎯 Learning Objective")

                st.write(plan["objective"])

                st.markdown("#### 🪜 Learning Steps")

                for index, step in enumerate(
                    plan["learning_steps"],
                    start=1
                ):

                    st.markdown(
                        f"""
                        <div class="learning-step">
                            <span class="step-number">STEP {index}</span>
                            {step}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown("#### 🏆 Expected Learning Outcome")

                st.success(plan["success_criteria"])

                st.success(
                    "Session successfully analysed and saved to student history."
                )

            except Exception as error:

                st.error("Unable to complete the student analysis.")

                st.exception(error)


# ============================================================
# 12. SESSION HISTORY
# ============================================================

with history_tab:

    st.markdown(
        '<div class="section-heading">Session History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'A record of previous student assessments and adaptive recommendations.'
        '</div>',
        unsafe_allow_html=True
    )

    current_history = load_history()

    if current_history.empty:

        st.info(
            "No sessions recorded yet. Complete an analysis to create your history."
        )

    else:

        current_history["timestamp"] = pd.to_datetime(
            current_history["timestamp"],
            errors="coerce"
        )

        student_options = sorted(
            current_history["student_id"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_student = st.selectbox(
            "Filter by Student",
            ["All Students"] + student_options,
            key="history_student_filter"
        )

        filtered_history = current_history.copy()

        if selected_student != "All Students":

            filtered_history = filtered_history[
                filtered_history["student_id"].astype(str)
                == selected_student
            ]

        st.metric(
            "Sessions in View",
            len(filtered_history)
        )

        display_columns = [
            "session_id",
            "timestamp",
            "student_id",
            "attention_state",
            "quiz_accuracy",
            "recommended_activity",
            "recommended_difficulty",
            "recommended_mode"
        ]

        st.dataframe(
            filtered_history[display_columns].sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Session Details")

        if not filtered_history.empty:

            session_choices = (
                filtered_history["session_id"]
                .astype(str)
                .tolist()
            )

            selected_session = st.selectbox(
                "Select a session",
                session_choices,
                key="session_detail_select"
            )

            selected_row = filtered_history[
                filtered_history["session_id"].astype(str)
                == selected_session
            ].iloc[0]

            st.write(
                f"**Student:** {selected_row['student_id']}"
            )

            st.write(
                f"**Attention state:** {selected_row['attention_state']}"
            )

            st.write(
                f"**Activity:** {selected_row['recommended_activity']}"
            )

            st.write(
                f"**Recommendations:** {selected_row['recommendations']}"
            )

        st.download_button(
            "⬇️ Download Session History CSV",
            data=current_history.to_csv(index=False).encode("utf-8"),
            file_name="neurolearn_session_history.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# 13. INDIVIDUAL STUDENT PROGRESS
# ============================================================

with progress_tab:

    st.markdown(
        '<div class="section-heading">Student Progress Tracking</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Follow individual learning sessions, performance trends and attention predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    progress_history = load_history()

    if progress_history.empty:

        st.info(
            "Student progress will appear here after the first recorded session."
        )

    else:

        progress_history["timestamp"] = pd.to_datetime(
            progress_history["timestamp"],
            errors="coerce"
        )

        student_options = sorted(
            progress_history["student_id"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_student = st.selectbox(
            "Choose Student",
            student_options,
            key="progress_student_filter"
        )

        student_df = progress_history[
            progress_history["student_id"].astype(str)
            == selected_student
        ].copy()

        student_df = student_df.sort_values(
            "timestamp"
        )

        student_df["quiz_accuracy"] = pd.to_numeric(
            student_df["quiz_accuracy"],
            errors="coerce"
        )

        student_df["study_duration"] = pd.to_numeric(
            student_df["study_duration"],
            errors="coerce"
        )

        student_df["predicted_probability"] = pd.to_numeric(
            student_df["predicted_probability"],
            errors="coerce"
        )

        student_df["session_number"] = range(
            1,
            len(student_df) + 1
        )

        # STUDENT SUMMARY

        total = len(student_df)

        mean_accuracy = student_df["quiz_accuracy"].mean()

        first_accuracy = student_df["quiz_accuracy"].iloc[0]

        latest_accuracy = student_df["quiz_accuracy"].iloc[-1]

        accuracy_change = latest_accuracy - first_accuracy

        mean_duration = student_df["study_duration"].mean()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Sessions", total)

        with col2:
            st.metric(
                "Average Accuracy",
                f"{mean_accuracy:.1f}%"
            )

        with col3:
            st.metric(
                "Latest Accuracy",
                f"{latest_accuracy:.1f}%",
                delta=f"{accuracy_change:+.1f} pp"
            )

        with col4:
            st.metric(
                "Average Study Time",
                f"{mean_duration:.1f} min"
            )

        st.divider()

        # ACCURACY TREND

        st.markdown("### 📈 Quiz Performance Trend")

        fig = px.line(
            student_df,
            x="session_number",
            y="quiz_accuracy",
            markers=True,
            text="quiz_accuracy",
            labels={
                "session_number": "Session Number",
                "quiz_accuracy": "Quiz Accuracy (%)"
            }
        )

        fig.update_traces(
            line=dict(
                color="#7EA7FF",
                width=4
            ),
            marker=dict(
                size=10,
                color="#79E2D2"
            )
        )

        fig.update_yaxes(
            range=[0, 100]
        )

        fig = style_chart(fig, 340)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ATTENTION OVER TIME

        st.markdown("### 🧠 Attention State Across Sessions")

        state_order = [
            "Focused",
            "Distracted",
            "Struggling"
        ]

        attention_counts = (
            student_df["attention_state"]
            .value_counts()
            .reindex(state_order, fill_value=0)
            .rename_axis("Attention State")
            .reset_index(name="Sessions")
        )

        fig = px.bar(
            attention_counts,
            x="Attention State",
            y="Sessions",
            color="Attention State",
            color_discrete_map=CHART_COLORS,
            text="Sessions"
        )

        fig.update_layout(
            showlegend=False
        )

        fig = style_chart(fig, 320)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ATTENTION PROBABILITIES

        probability_columns = [
            "focused_probability",
            "distracted_probability",
            "struggling_probability"
        ]

        if all(
            column in student_df.columns
            for column in probability_columns
        ):

            st.markdown("### Predicted Attention Probabilities Over Time")

            probability_df = student_df[
                ["session_number"] + probability_columns
            ].copy()

            probability_df = probability_df.rename(
                columns={
                    "focused_probability": "Focused",
                    "distracted_probability": "Distracted",
                    "struggling_probability": "Struggling"
                }
            )

            probability_long = probability_df.melt(
                id_vars=["session_number"],
                var_name="Attention State",
                value_name="Predicted Probability"
            )

            probability_long["Predicted Probability"] = pd.to_numeric(
                probability_long["Predicted Probability"],
                errors="coerce"
            )

            fig = px.line(
                probability_long,
                x="session_number",
                y="Predicted Probability",
                color="Attention State",
                markers=True,
                color_discrete_map=CHART_COLORS,
                labels={
                    "session_number": "Session Number",
                    "Predicted Probability": "Probability (%)"
                }
            )

            fig.update_yaxes(
                range=[0, 100]
            )

            fig = style_chart(fig, 340)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # SESSION TABLE

        st.markdown("### 📋 Individual Learning Records")

        st.dataframe(
            student_df[
                [
                    "session_number",
                    "timestamp",
                    "attention_state",
                    "quiz_accuracy",
                    "study_duration",
                    "recommended_activity",
                    "recommended_difficulty"
                ]
            ].sort_values(
                "session_number",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        
        # QUIZ ANALYTICS

        st.divider()

        st.markdown("### 📝 Quiz Analytics")

        try:
            quiz_history = pd.read_csv("outputs/quiz_results.csv")

        except (FileNotFoundError, pd.errors.EmptyDataError):
            quiz_history = pd.DataFrame()

        if quiz_history.empty:

            st.info(
                "No quiz attempts have been recorded yet. "
                "Complete a practice quiz to view quiz analytics."
            )

        else:

            required_columns = [
                "timestamp",
                "student_id",
                "topic",
                "difficulty",
                "correct_answers",
                "total_questions",
                "score_percentage"
            ]

            if not all(
                column in quiz_history.columns
                for column in required_columns
            ):

                st.warning(
                    "The quiz results file is missing required columns."
                )

            else:

                quiz_history["student_id"] = (
                    quiz_history["student_id"].astype(str)
                )

                student_quizzes = quiz_history[
                    quiz_history["student_id"] == selected_student
                ].copy()

                if student_quizzes.empty:

                    st.info(
                        "This student has not attempted any practice quizzes yet."
                    )

                else:

                    # DATA CLEANING

                    student_quizzes["timestamp"] = pd.to_datetime(
                        student_quizzes["timestamp"],
                        errors="coerce"
                    )

                    student_quizzes["score_percentage"] = pd.to_numeric(
                        student_quizzes["score_percentage"],
                        errors="coerce"
                    )

                    student_quizzes["total_questions"] = pd.to_numeric(
                        student_quizzes["total_questions"],
                        errors="coerce"
                    )

                    student_quizzes["correct_answers"] = pd.to_numeric(
                        student_quizzes["correct_answers"],
                        errors="coerce"
                    )

                    student_quizzes = student_quizzes.dropna(
                        subset=["score_percentage", "timestamp"]
                    )

                    student_quizzes = student_quizzes.sort_values(
                        "timestamp"
                    ).reset_index(drop=True)

                    if student_quizzes.empty:

                        st.info(
                            "There are no valid quiz records to display."
                        )

                    else:

                        # QUIZ SUMMARY METRICS

                        total_quizzes = len(student_quizzes)

                        average_quiz_score = (
                            student_quizzes["score_percentage"].mean()
                        )

                        latest_quiz_score = (
                            student_quizzes["score_percentage"].iloc[-1]
                        )

                        best_quiz_score = (
                            student_quizzes["score_percentage"].max()
                        )

                        q1, q2, q3, q4 = st.columns(4)

                        with q1:
                            st.metric(
                                "Quizzes Attempted",
                                total_quizzes
                            )

                        with q2:
                            st.metric(
                                "Average Quiz Score",
                                f"{average_quiz_score:.1f}%"
                            )

                        with q3:
                            st.metric(
                                "Latest Quiz Score",
                                f"{latest_quiz_score:.1f}%"
                            )

                        with q4:
                            st.metric(
                                "Best Quiz Score",
                                f"{best_quiz_score:.1f}%"
                            )

                        st.divider()

                        # QUIZ PERFORMANCE TREND

                        st.markdown("#### 📈 Quiz Performance Trend")

                        student_quizzes["attempt_number"] = range(
                            1,
                            len(student_quizzes) + 1
                        )

                        fig = px.line(
                            student_quizzes,
                            x="attempt_number",
                            y="score_percentage",
                            markers=True,
                            text="score_percentage",
                            labels={
                                "attempt_number": "Quiz Attempt",
                                "score_percentage": "Score (%)"
                            }
                        )

                        fig.update_traces(
                            line=dict(
                                color="#7EA7FF",
                                width=4
                            ),
                            marker=dict(
                                size=10,
                                color="#79E2D2"
                            ),
                            texttemplate="%{text:.1f}%",
                            textposition="top center"
                        )

                        fig.update_yaxes(range=[0, 100])

                        fig = style_chart(fig, 340)

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        # TOPIC-WISE PERFORMANCE

                        st.markdown("#### 📚 Topic-wise Performance")

                        topic_performance = (
                            student_quizzes
                            .groupby("topic", as_index=False)
                            ["score_percentage"]
                            .mean()
                            .sort_values(
                                "score_percentage",
                                ascending=False
                            )
                        )

                        fig = px.bar(
                            topic_performance,
                            x="topic",
                            y="score_percentage",
                            color="topic",
                            text="score_percentage",
                            labels={
                                "topic": "Topic",
                                "score_percentage": "Average Score (%)"
                            }
                        )

                        fig.update_traces(
                            texttemplate="%{text:.1f}%",
                            textposition="outside"
                        )

                        fig.update_yaxes(range=[0, 110])

                        fig.update_layout(showlegend=False)

                        fig = style_chart(fig, 320)

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        # DIFFICULTY PROGRESSION

                        st.markdown("#### 🎯 Difficulty-wise Performance")

                        difficulty_order = [
                            "Easy",
                            "Medium",
                            "Hard"
                        ]

                        difficulty_performance = (
                            student_quizzes
                            .groupby("difficulty", as_index=False)
                            .agg(
                                Average_Score=("score_percentage", "mean"),
                                Attempts=("score_percentage", "count")
                            )
                        )

                        difficulty_performance["difficulty"] = pd.Categorical(
                            difficulty_performance["difficulty"],
                            categories=difficulty_order,
                            ordered=True
                        )

                        difficulty_performance = (
                            difficulty_performance
                            .sort_values("difficulty")
                        )

                        fig = px.bar(
                            difficulty_performance,
                            x="difficulty",
                            y="Average_Score",
                            text="Average_Score",
                            labels={
                                "difficulty": "Difficulty Level",
                                "Average_Score": "Average Score (%)"
                            },
                            category_orders={
                                "difficulty": difficulty_order
                            }
                        )

                        fig.update_traces(
                            texttemplate="%{text:.1f}%",
                            textposition="outside"
                        )

                        fig.update_yaxes(range=[0, 110])

                        fig = style_chart(fig, 320)

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.markdown("**Difficulty attempt summary**")

                        st.dataframe(
                            difficulty_performance,
                            use_container_width=True,
                            hide_index=True
                        )

                        # LEARNING INSIGHTS

                        st.markdown("#### 💡 Learning Insights")

                        weakest_topic = topic_performance.iloc[-1]

                        strongest_topic = topic_performance.iloc[0]

                        if weakest_topic["score_percentage"] < 70:

                            st.warning(
                                f"**Needs more practice:** "
                                f"{weakest_topic['topic']} "
                                f"(average score: "
                                f"{weakest_topic['score_percentage']:.1f}%). "
                                "Consider revisiting the concepts and "
                                "attempting more practice questions."
                            )

                        else:

                            st.success(
                                "The student is performing well across "
                                "the attempted topics."
                            )

                        st.info(
                            f"**Strongest topic:** {strongest_topic['topic']} "
                            f"({strongest_topic['score_percentage']:.1f}%)."
                        )

                        if latest_quiz_score >= 80:

                            st.success(
                                "The latest quiz score indicates strong "
                                "performance. The adaptive quiz engine "
                                "may recommend a higher difficulty."
                            )

                        elif latest_quiz_score < 50:

                            st.warning(
                                "The latest quiz score indicates that "
                                "revision and easier practice may be useful."
                            )

                        # RECENT QUIZ RECORDS

                        st.markdown("#### 📋 Recent Quiz Attempts")

                        display_quizzes = student_quizzes[
                            [
                                "timestamp",
                                "topic",
                                "difficulty",
                                "correct_answers",
                                "total_questions",
                                "score_percentage"
                            ]
                        ].sort_values(
                            "timestamp",
                            ascending=False
                        ).copy()

                        display_quizzes["score_percentage"] = (
                            display_quizzes["score_percentage"].map(
                                lambda value: f"{value:.1f}%"
                            )
                        )

                        st.dataframe(
                            display_quizzes,
                            use_container_width=True,
                            hide_index=True
                        )

        st.caption(
            "Progress charts describe changes in recorded session and quiz "
            "metrics. They do not prove that the tutoring system caused "
            "improvement."
        )


# ==================================================
# PRACTICE QUIZ TAB
# ==================================================

with quiz_tab:

    st.markdown("## 📝 Interactive Practice Quiz")
    st.write(
        "Test your knowledge, receive instant feedback, "
        "and adapt your next learning session."
    )

    st.markdown("---")

    # Student details
    student_id = st.text_input(
        "Student ID",
        value="STU-001",
        key="quiz_student_id"
    ).strip()

    # Topic selection
    topics = get_available_topics()

    selected_topic = st.selectbox(
        "Choose a topic",
        topics,
        key="quiz_topic"
    )

    # Previous quiz score for this student and topic
    import os
    import pandas as pd

    results_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs",
        "quiz_results.csv"
    )

    previous_score = None

    if os.path.exists(results_path):
        previous_data = pd.read_csv(results_path)

        previous_data = previous_data[
            (previous_data["student_id"] == student_id) &
            (previous_data["topic"] == selected_topic)
        ]

        if not previous_data.empty:
            previous_score = float(
                previous_data.iloc[-1]["score_percentage"]
            )

    # Adaptive difficulty
    if previous_score is None:
        recommended_difficulty = "Easy"
        st.info("Welcome! Start with an Easy-level quiz.")

    else:
        previous_difficulty = str(
            previous_data.iloc[-1]["difficulty"]
        )

        recommended_difficulty = get_next_difficulty(
            previous_score,
            previous_difficulty
        )

        st.info(
            f"Your previous score was {previous_score:.1f}%. "
            f"Recommended next difficulty: {recommended_difficulty}."
        )

    difficulties = ["Easy", "Medium", "Hard"]

    selected_difficulty = st.selectbox(
        "Select difficulty",
        difficulties,
        index=difficulties.index(recommended_difficulty),
        key="quiz_difficulty"
    )

    st.markdown("---")

    # Start quiz
    if st.button("🚀 Start Quiz", type="primary"):

        import uuid

        try:
            questions = generate_quiz(
                selected_topic,
                selected_difficulty,
                number_of_questions=5
            )

            st.session_state["active_quiz"] = questions
            st.session_state["active_quiz_id"] = str(uuid.uuid4())
            st.session_state["quiz_result"] = None
            st.session_state["quiz_saved"] = False
            st.session_state["quiz_metadata"] = {
                "student_id": student_id,
                "topic": selected_topic,
                "difficulty": selected_difficulty
            }

        except ValueError as error:
            st.error(str(error))

    # Display active quiz
    questions = st.session_state.get("active_quiz")

    if questions:

        quiz_id = st.session_state.get("active_quiz_id")

        st.markdown("### Answer the following questions")

        st.caption(
            f"Topic: {selected_topic} | "
            f"Questions available: {len(questions)}"
        )

        with st.form(key=f"quiz_form_{quiz_id}"):

            user_answers = {}

            for index, question in enumerate(questions):

                st.markdown(
                    f"**Question {index + 1}. "
                    f"{question['question']}**"
                )

                answer = st.radio(
                    "Select your answer:",
                    question["options"],
                    index=None,
                    key=f"{quiz_id}_{question['id']}",
                    label_visibility="collapsed"
                )

                user_answers[question["id"]] = answer

                st.markdown("")

            submitted = st.form_submit_button(
                "Submit Quiz",
                type="primary"
            )

        if submitted:

            if any(answer is None for answer in user_answers.values()):
                st.warning("Please answer every question before submitting.")

            else:
                result = evaluate_quiz(questions, user_answers)

                st.session_state["quiz_result"] = result

                metadata = st.session_state["quiz_metadata"]

                if not st.session_state.get("quiz_saved", False):

                    save_quiz_result(
                        student_id=metadata["student_id"],
                        topic=metadata["topic"],
                        difficulty=metadata["difficulty"],
                        result=result
                    )

                    st.session_state["quiz_saved"] = True

    # Display result
    result = st.session_state.get("quiz_result")

    if result:

        st.markdown("---")
        st.markdown("## 🎯 Quiz Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Correct Answers",
            f"{result['correct']}/{result['total']}"
        )

        col2.metric(
            "Score",
            f"{result['percentage']:.1f}%"
        )

        col3.metric(
            "Next Difficulty",
            get_next_difficulty(
                result["percentage"],
                st.session_state["quiz_metadata"]["difficulty"]
            )
        )

        if result["percentage"] >= 80:
            st.success("Excellent performance! You are ready for a greater challenge.")

        elif result["percentage"] >= 50:
            st.info("Good effort! Keep practising to strengthen your understanding.")

        else:
            st.warning("Let's revisit the fundamentals and practise more.")

        st.markdown("### Answer Review")

        for index, item in enumerate(result["feedback"]):

            st.markdown(f"**Question {index + 1}: {item['question']}**")

            st.write(f"Your answer: {item['selected_answer']}")

            st.write(f"Correct answer: {item['correct_answer']}")

            if item["is_correct"]:
                st.success("Correct answer!")

            else:
                st.error("Incorrect answer.")

            st.caption(f"Explanation: {item['explanation']}")

            st.markdown("---")

        st.success("Your quiz result has been saved.")

        if st.button("Start Another Quiz"):
            st.session_state["active_quiz"] = None
            st.session_state["quiz_result"] = None
            st.session_state["quiz_saved"] = False
            st.rerun()


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    ✦ NEUROLEARN · AI-BASED ATTENTION-AWARE PERSONALIZED TUTORING
    <br><br>
    Built with Python · Machine Learning · Streamlit · Plotly
    <br>
    Academic Research Prototype | 2026
</div>
""", unsafe_allow_html=True)
