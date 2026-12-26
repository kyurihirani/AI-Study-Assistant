
import streamlit as st
import pandas as pd
import random
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# PAGE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
}

[data-testid="stSidebar"] {
    background-color: #142D4E;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #142D4E;
    font-size: 34px;
    font-weight: 700;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
}

.hero {
    background: linear-gradient(120deg, #193B63, #3978B9);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #E5EFFB;
    font-size: 16px;
}

.feature-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCE6F2;
    min-height: 155px;
}

.feature-card h3 {
    color: #193B63;
}

.feature-card p {
    color: #64748B;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE6F2;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #8492A6;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# DATASET
# =====================================================

DATA_FILE = BASE_DIR / "study_data.csv"


def load_data():

    if DATA_FILE.exists():

        try:
            data = pd.read_csv(DATA_FILE)

            data.columns = data.columns.str.strip().str.lower()

            required = ["subject", "question", "answer"]

            if all(column in data.columns for column in required):
                return data[required].dropna()

        except Exception as error:
            st.error(f"Dataset error: {error}")

    # Sample data if CSV file is missing

    return pd.DataFrame([
        {
            "subject": "Python",
            "question": "What is Python?",
            "answer": "Python is a high-level, interpreted programming language."
        },
        {
            "subject": "Python",
            "question": "What is a variable?",
            "answer": "A variable is a name used to store data in a program."
        },
        {
            "subject": "Artificial Intelligence",
            "question": "What is Artificial Intelligence?",
            "answer": "Artificial Intelligence is the ability of machines to perform tasks that normally require human intelligence."
        },
        {
            "subject": "Machine Learning",
            "question": "What is Machine Learning?",
            "answer": "Machine Learning is a branch of AI that allows computers to learn patterns from data."
        },
        {
            "subject": "Database",
            "question": "What is DBMS?",
            "answer": "DBMS stands for Database Management System. It is software used to store and manage data."
        }
    ])


df = load_data()


# =====================================================
# SESSION STATE
# =====================================================

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"

if "page_selector" not in st.session_state:
    st.session_state.page_selector = "Dashboard"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "quiz_questions" not in st.session_state:
    st.session_state.quiz_questions = []

if "quiz_index" not in st.session_state:
    st.session_state.quiz_index = 0

if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0

if "quiz_answered" not in st.session_state:
    st.session_state.quiz_answered = False

if "quiz_selected" not in st.session_state:
    st.session_state.quiz_selected = None

if "total_answered" not in st.session_state:
    st.session_state.total_answered = 0

if "correct_answers" not in st.session_state:
    st.session_state.correct_answers = 0

if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False


# =====================================================
# NAVIGATION FUNCTIONS
# =====================================================

PAGES = [
    "Dashboard",
    "AI Study Chat",
    "Practice Quiz",
    "My Progress",
    "Study Library"
]


def navigate(page):
    # Update navigation using a button callback
    st.session_state.current_page = page
    st.session_state.page_selector = page


def start_quiz():

    questions = df.to_dict("records")

    random.shuffle(questions)

    st.session_state.quiz_questions = questions[:min(10, len(questions))]
    st.session_state.quiz_index = 0
    st.session_state.quiz_score = 0
    st.session_state.quiz_answered = False
    st.session_state.quiz_selected = None
    st.session_state.quiz_finished = False


def start_quiz_and_navigate(page):

    start_quiz()
    navigate(page)


def sidebar_navigation():

    st.session_state.current_page = st.session_state.page_selector


# =====================================================
# AI QUESTION ANSWERING
# =====================================================

def get_answer(user_question):

    if df.empty:
        return "No study data is available."

    documents = (
        df["question"].astype(str) + " " +
        df["answer"].astype(str) + " " +
        df["subject"].astype(str)
    ).tolist()

    try:

        vectorizer = TfidfVectorizer(stop_words="english")

        vectors = vectorizer.fit_transform(
            documents + [user_question]
        )

        similarity = cosine_similarity(
            vectors[-1],
            vectors[:-1]
        )[0]

        best_index = similarity.argmax()
        best_score = similarity[best_index]

        if best_score < 0.05:

            return (
                "Sorry, I could not find a relevant answer "
                "in your study dataset. Try asking another question."
            )

        result = df.iloc[best_index]

        return (
            f"**Subject:** {result['subject']}\n\n"
            f"**Answer:** {result['answer']}"
        )

    except Exception:

        return "I could not process your question. Please try again."


# =====================================================
# NEXT QUIZ QUESTION
# =====================================================

def next_question():

    st.session_state.quiz_index += 1
    st.session_state.quiz_answered = False
    st.session_state.quiz_selected = None

    if st.session_state.quiz_index >= len(st.session_state.quiz_questions):
        st.session_state.quiz_finished = True


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <h2>📚 StudyMate AI</h2>
    <p>Your personal learning assistant</p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### MAIN MENU")

    st.radio(
        "Navigation",
        PAGES,
        key="page_selector",
        on_change=sidebar_navigation,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### YOUR LEARNING")

    st.write(f"📖 Study Questions: {len(df)}")

    st.write(
        f"💬 Chat Questions: {len(st.session_state.chat_history)}"
    )

    st.write(
        f"📝 Quiz Score: {st.session_state.quiz_score}"
    )

    st.markdown("---")

    st.caption("AI-Powered Study Assistant")


# =====================================================
# CURRENT PAGE
# =====================================================

page = st.session_state.current_page


# =====================================================
# 1. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Welcome to StudyMate AI 👋</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your personal AI-powered learning platform.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    <div class="hero">
        <h1>Learn Smarter. Study Better.</h1>
        <p>
        Ask questions, practice quizzes and track your learning progress
        in one place.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Dashboard statistics

    c1, c2, c3 = st.columns(3)

    c1.metric("Study Questions", len(df))

    c2.metric(
        "Questions Asked",
        len(st.session_state.chat_history)
    )

    c3.metric(
        "Correct Quiz Answers",
        st.session_state.correct_answers
    )

    st.write("")

    st.markdown("## Explore Your Learning Tools")

    col1, col2, col3 = st.columns(3)

    # AI Study Chat

    with col1:

        st.markdown("""
        <div class="feature-card">
            <h3>💬 AI Study Chat</h3>
            <p>Ask questions and get answers from your study materials.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Study Chat",
            use_container_width=True,
            on_click=navigate,
            args=("AI Study Chat",)
        )

    # Practice Quiz

    with col2:

        st.markdown("""
        <div class="feature-card">
            <h3>📝 Practice Quiz</h3>
            <p>Test your knowledge with questions from your dataset.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Start Quiz",
            use_container_width=True,
            on_click=start_quiz_and_navigate,
            args=("Practice Quiz",)
        )

    # My Progress

    with col3:

        st.markdown("""
        <div class="feature-card">
            <h3>📊 My Progress</h3>
            <p>View your quiz performance and learning activity.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "View Progress",
            use_container_width=True,
            on_click=navigate,
            args=("My Progress",)
        )

    st.write("")

    st.markdown("## How to Get Started")

    st.info("""
    1. Open AI Study Chat to ask a study question.
    2. Open Practice Quiz to test your knowledge.
    3. Visit Study Library to explore available subjects.
    4. Check My Progress to view your quiz results.
    """)


# =====================================================
# 2. AI STUDY CHAT
# =====================================================

elif page == "AI Study Chat":

    st.markdown(
        '<div class="main-title">💬 AI Study Chat</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Ask questions from your study materials.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Display chat history

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat input

    user_question = st.chat_input("Ask your study question...")

    if user_question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        answer = get_answer(user_question)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    # Clear chat

    if st.button("Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()


# =====================================================
# 3. PRACTICE QUIZ
# =====================================================

elif page == "Practice Quiz":

    st.markdown(
        '<div class="main-title">📝 Practice Quiz</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Test your knowledge using your study dataset.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Start quiz

    if not st.session_state.quiz_questions:

        st.info("Start a quiz to begin practicing.")

        st.button(
            "Start New Quiz",
            type="primary",
            on_click=start_quiz
        )

    # Quiz completed

    elif st.session_state.quiz_finished:

        total = len(st.session_state.quiz_questions)

        score = st.session_state.quiz_score

        st.success("Quiz Completed! 🎉")

        st.metric("Your Score", f"{score} / {total}")

        percentage = (score / total) * 100 if total else 0

        st.progress(percentage / 100)

        st.write(f"Your result: **{percentage:.1f}%**")

        st.button(
            "Try Again",
            type="primary",
            on_click=start_quiz
        )

    # Quiz questions

    else:

        question_data = st.session_state.quiz_questions[
            st.session_state.quiz_index
        ]

        total = len(st.session_state.quiz_questions)

        current = st.session_state.quiz_index + 1

        st.progress(current / total)

        st.write(f"Question {current} of {total}")

        st.markdown(f"### {question_data['question']}")

        st.caption(f"Subject: {question_data['subject']}")

        # Correct answer

        correct_answer = str(question_data["answer"])

        # Other possible answers

        other_answers = [
            str(row["answer"])
            for row in df.to_dict("records")
            if str(row["answer"]) != correct_answer
        ]

        distractors = random.sample(
            other_answers,
            min(3, len(other_answers))
        )

        # Create options

        options = list(set([correct_answer] + distractors))

        random.shuffle(options)

        selected_answer = st.radio(
            "Select your answer:",
            options,
            key=f"quiz_option_{st.session_state.quiz_index}",
            disabled=st.session_state.quiz_answered
        )

        # Submit answer

        if not st.session_state.quiz_answered:

            if st.button("Submit Answer", type="primary"):

                st.session_state.quiz_selected = selected_answer

                st.session_state.quiz_answered = True

                st.session_state.total_answered += 1

                if selected_answer == correct_answer:

                    st.session_state.quiz_score += 1

                    st.session_state.correct_answers += 1

                st.rerun()

        # Show result

        else:

            if st.session_state.quiz_selected == correct_answer:

                st.success("Correct answer! 🎉")

            else:

                st.error("Incorrect answer.")

            st.write("**Correct Answer:**", correct_answer)

            if st.button("Next Question", type="primary"):

                next_question()

                st.rerun()


# =====================================================
# 4. MY PROGRESS
# =====================================================

elif page == "My Progress":

    st.markdown(
        '<div class="main-title">📊 My Learning Progress</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Track your learning activity and quiz performance.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Questions Asked",
        len(st.session_state.chat_history) // 2
    )

    c2.metric(
        "Quiz Questions Answered",
        st.session_state.total_answered
    )

    c3.metric(
        "Correct Answers",
        st.session_state.correct_answers
    )

    st.write("")

    st.markdown("### Quiz Performance")

    if st.session_state.total_answered > 0:

        accuracy = (
            st.session_state.correct_answers /
            st.session_state.total_answered
        ) * 100

        st.progress(accuracy / 100)

        st.write(f"**Accuracy:** {accuracy:.1f}%")

    else:

        st.info("Complete a quiz to see your performance.")

    st.markdown("### Learning Activity")

    st.write(
        f"Available study questions: **{len(df)}**"
    )

    st.write(
        f"Total chat messages: **{len(st.session_state.chat_history)}**"
    )

    st.button(
        "Go to Practice Quiz",
        type="primary",
        on_click=navigate,
        args=("Practice Quiz",)
    )


# =====================================================
# 5. STUDY LIBRARY
# =====================================================

elif page == "Study Library":

    st.markdown(
        '<div class="main-title">📚 Study Library</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore your available study materials.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    if df.empty:

        st.warning("No study materials available.")

    else:

        subjects = sorted(
            df["subject"].astype(str).unique()
        )

        selected_subject = st.selectbox(
            "Select Subject",
            ["All Subjects"] + subjects
        )

        if selected_subject == "All Subjects":

            filtered_data = df

        else:

            filtered_data = df[
                df["subject"].astype(str) == selected_subject
            ]

        st.write(
            f"**Total Questions:** {len(filtered_data)}"
        )

        for index, row in filtered_data.iterrows():

            with st.expander(
                f"📖 {row['subject']} — {row['question']}"
            ):

                st.markdown("**Question:**")

                st.write(row["question"])

                st.markdown("**Answer:**")

                st.write(row["answer"])


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    '<div class="footer">StudyMate AI | AI-Powered Study Assistant</div>',
    unsafe_allow_html=True
)
