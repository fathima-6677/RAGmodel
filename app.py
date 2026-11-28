"""
QuizRAG – Retrieval-Augmented AI Quiz Generator
Main Streamlit application entry point.
"""

import streamlit as st
from dotenv import load_dotenv

from pdf_processor import extract_text_from_pdf, chunk_pages
from vector_store import VectorStore
from llm_client import answer_question, generate_quiz

load_dotenv()

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="QuizRAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ---- Global ---- */
    html, body, [class*="css"] {
        font-family: "Segoe UI", sans-serif;
    }

    /* ---- Header ---- */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #1a1a2e;
        line-height: 1.1;
        margin-bottom: 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #555;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }

    /* ---- Tabs ---- */
    button[data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 600;
    }

    /* ---- Cards ---- */
    .info-card {
        background: #f0f4ff;
        border-left: 4px solid #4f8ef7;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.93rem;
    }

    /* ---- Quiz ---- */
    .question-box {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
    .score-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .score-banner h2 { margin: 0; font-size: 2rem; }
    .score-banner p  { margin: 0.25rem 0 0; font-size: 1rem; opacity: 0.9; }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: #1a1a2e;
    }
    section[data-testid="stSidebar"] * {
        color: #e8eaf6 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label {
        color: #b0bec5 !important;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "vector_store": None,
        "doc_name": None,
        "page_count": 0,
        "chat_history": [],
        "quiz_questions": [],
        "quiz_index": 0,
        "quiz_answers": {},
        "quiz_submitted": {},
        "quiz_done": False,
        "do_generate": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 QuizRAG")
    st.markdown("---")

    st.markdown("### 📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload your study material in PDF format.",
    )

    if uploaded_file:
        with st.spinner("Processing PDF…"):
            try:
                pages, page_count = extract_text_from_pdf(uploaded_file)

                if not pages:
                    st.error("⚠️ No readable text found in this PDF.")
                else:
                    chunks = chunk_pages(pages)
                    vs = VectorStore()
                    vs.build(chunks)

                    st.session_state.vector_store = vs
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.page_count = page_count
                    # Reset quiz and chat on new upload
                    st.session_state.chat_history = []
                    st.session_state.quiz_questions = []
                    st.session_state.quiz_index = 0
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = {}
                    st.session_state.quiz_done = False

            except Exception as e:
                st.error(f"Failed to process PDF: {e}")

    st.markdown("---")

    # Document status
    st.markdown("### 📊 Document Status")
    if st.session_state.doc_name:
        st.success("✅ Document loaded")
        st.markdown(
            f"""
            <div class="info-card">
            📄 <strong>{st.session_state.doc_name}</strong><br>
            🗒️ {st.session_state.page_count} pages &nbsp;|&nbsp;
            🔢 {len(st.session_state.vector_store.chunks)} chunks
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No document loaded yet.")

    st.markdown("---")

    # Quiz settings
    st.markdown("### ⚙️ Quiz Settings")
    quiz_difficulty = st.selectbox(
        "Difficulty", ["Easy", "Medium", "Hard"], index=1
    )
    quiz_num_questions = st.selectbox(
        "Number of questions", [5, 10, 15], index=0
    )

# ─────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────
st.markdown(
    '<h1 class="hero-title">🎓 QuizRAG</h1>'
    '<p class="hero-sub">Turn your study materials into intelligent quizzes.</p>',
    unsafe_allow_html=True,
)

tab_qa, tab_quiz = st.tabs(["💬 Ask Your Document", "📝 Generate Quiz"])

# ══════════════════════════════════════════════
# TAB 1 – Q&A
# ══════════════════════════════════════════════
with tab_qa:
    if not st.session_state.vector_store:
        st.info("👈 Upload a PDF from the sidebar to get started.")
    else:
        # Render chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📚 Retrieved Sources", expanded=False):
                        for src in msg["sources"]:
                            st.markdown(
                                f"**Page {src['page']}** &nbsp;·&nbsp; "
                                f"*score: {src['score']:.2f}*\n\n"
                                f"> {src['text'][:300]}{'…' if len(src['text']) > 300 else ''}"
                            )

        # Chat input
        user_question = st.chat_input("Ask a question about your document…")
        if user_question:
            # Show user message immediately
            with st.chat_message("user"):
                st.markdown(user_question)

            st.session_state.chat_history.append(
                {"role": "user", "content": user_question, "sources": []}
            )

            with st.chat_message("assistant"):
                with st.spinner("Searching document and generating answer…"):
                    try:
                        sources = st.session_state.vector_store.search(
                            user_question, top_k=5
                        )
                        answer = answer_question(user_question, sources)
                    except Exception as e:
                        answer = f"⚠️ Error: {e}"
                        sources = []

                st.markdown(answer)
                if sources:
                    with st.expander("📚 Retrieved Sources", expanded=False):
                        for src in sources:
                            st.markdown(
                                f"**Page {src['page']}** &nbsp;·&nbsp; "
                                f"*score: {src['score']:.2f}*\n\n"
                                f"> {src['text'][:300]}{'…' if len(src['text']) > 300 else ''}"
                            )

            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

# ══════════════════════════════════════════════
# TAB 2 – Quiz
# ══════════════════════════════════════════════
with tab_quiz:
    if not st.session_state.vector_store:
        st.info("👈 Upload a PDF from the sidebar to get started.")
    else:
        # ── Generate button ──────────────────────
        col_gen, col_spacer = st.columns([2, 5])
        with col_gen:
            if st.button("🚀 Generate Quiz", use_container_width=True, type="primary"):
                st.session_state["do_generate"] = True

        if st.session_state.get("do_generate", False):
            st.session_state["do_generate"] = False
            with st.spinner(f"Generating {quiz_num_questions} {quiz_difficulty} questions…"):
                try:
                    all_chunks = st.session_state.vector_store.chunks
                    step = max(1, len(all_chunks) // 8)
                    sampled = all_chunks[::step][:8]

                    questions = generate_quiz(
                        context_chunks=sampled,
                        num_questions=quiz_num_questions,
                        difficulty=quiz_difficulty,
                    )
                    if not questions:
                        st.error("Quiz generation returned no questions. Try again.")
                    else:
                        st.session_state.quiz_questions = questions
                        st.session_state.quiz_index = 0
                        st.session_state.quiz_answers = {}
                        st.session_state.quiz_submitted = {}
                        st.session_state.quiz_done = False
                except Exception as e:
                    st.error(f"Quiz generation failed: {e}")

        # ── Quiz display ─────────────────────────
        questions = st.session_state.get("quiz_questions", [])
        if not questions:
            st.markdown(
                "Configure difficulty and question count in the sidebar, "
                "then click **Generate Quiz**."
            )
        elif st.session_state.quiz_done:
            # Score summary
            correct = sum(
                1
                for i, q in enumerate(questions)
                if st.session_state.quiz_answers.get(i) == q["answer"]
            )
            total = len(questions)
            pct = int(correct / total * 100)

            st.markdown(
                f"""
                <div class="score-banner">
                    <h2>🏆 Quiz Complete!</h2>
                    <p>You scored <strong>{correct} / {total}</strong> ({pct}%)</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show all questions with results
            for i, q in enumerate(questions):
                chosen = st.session_state.quiz_answers.get(i)
                correct_ans = q["answer"]
                is_correct = chosen == correct_ans

                icon = "✅" if is_correct else "❌"
                st.markdown(
                    f"**Q{i+1}. {q['question']}**  {icon}",
                )
                for opt in q["options"]:
                    letter = opt[0]  # "A", "B", "C", "D"
                    marker = ""
                    if letter == correct_ans:
                        marker = " ✔️ *(correct)*"
                    elif letter == chosen and not is_correct:
                        marker = " *(your answer)*"
                    st.markdown(f"&nbsp;&nbsp;{opt}{marker}")
                st.caption(f"💡 {q['explanation']}")
                st.markdown("---")

            if st.button("🔄 Restart Quiz", type="secondary"):
                st.session_state.quiz_index = 0
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = {}
                st.session_state.quiz_done = False
                st.rerun()

        else:
            # One question at a time
            idx = st.session_state.quiz_index
            q = questions[idx]
            total = len(questions)

            st.markdown(
                f"**Question {idx + 1} of {total}** &nbsp;·&nbsp; "
                f"*{quiz_difficulty}*"
            )
            st.progress((idx) / total)

            st.markdown(
                f'<div class="question-box"><strong>Q: {q["question"]}</strong></div>',
                unsafe_allow_html=True,
            )

            already_submitted = st.session_state.quiz_submitted.get(idx, False)

            chosen = st.radio(
                "Select your answer:",
                options=[opt[0] for opt in q["options"]],  # "A","B","C","D"
                format_func=lambda x: next(
                    o for o in q["options"] if o.startswith(x)
                ),
                key=f"q_{idx}",
                disabled=already_submitted,
            )

            if not already_submitted:
                if st.button("✔️ Submit Answer", key=f"submit_{idx}"):
                    st.session_state.quiz_answers[idx] = chosen
                    st.session_state.quiz_submitted[idx] = True
                    st.rerun()
            else:
                stored = st.session_state.quiz_answers[idx]
                is_correct = stored == q["answer"]
                if is_correct:
                    st.success("✅ Correct!")
                else:
                    correct_opt = next(
                        o for o in q["options"] if o.startswith(q["answer"])
                    )
                    st.error(f"❌ Incorrect. The correct answer is: **{correct_opt}**")

                st.info(f"💡 **Explanation:** {q['explanation']}")

                # Navigation
                col_prev, col_next = st.columns(2)
                with col_prev:
                    if idx > 0:
                        if st.button("⬅️ Previous", key=f"prev_{idx}"):
                            st.session_state.quiz_index -= 1
                            st.rerun()
                with col_next:
                    if idx < total - 1:
                        if st.button("Next ➡️", key=f"next_{idx}", type="primary"):
                            st.session_state.quiz_index += 1
                            st.rerun()
                    else:
                        if st.button(
                            "🏁 Finish Quiz", key=f"finish_{idx}", type="primary"
                        ):
                            st.session_state.quiz_done = True
                            st.rerun()
