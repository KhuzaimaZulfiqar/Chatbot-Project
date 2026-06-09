"""
app.py -- Main Streamlit Chatbot Application
=============================================
This is the entry point of the Cypheron Technologies FAQ Chatbot.
Run it with: streamlit run app.py

Features:
  - Modern, polished chat interface using Streamlit chat components
  - NLP-powered question matching (TF-IDF + Cosine Similarity)
  - Self-learning: bot learns new answers from users in real-time
  - Persistent knowledge base saved to JSON
  - Confidence score display for transparency
"""

import json
import os
import streamlit as st
from matching_engine import MatchingEngine

# ----------------------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------------------
# Must be the FIRST Streamlit command in the script
st.set_page_config(
    page_title="Cypheron Technologies -- FAQ Chatbot",
    page_icon="C",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------
# 2. CUSTOM CSS FOR PREMIUM LOOK
# ----------------------------------------------
st.markdown("""
<style>
    /* -- Import Google Font -- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* -- Global Styles -- */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* -- Main Header -- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #8892b0;
        font-size: 1rem;
        font-weight: 400;
    }

    /* -- Chat Container -- */
    .stChatMessage {
        border-radius: 16px !important;
        margin-bottom: 0.5rem !important;
        backdrop-filter: blur(10px);
    }

    /* -- Confidence Badge -- */
    .confidence-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-top: 6px;
        letter-spacing: 0.3px;
    }
    .confidence-high {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #333;
    }
    .confidence-low {
        background: linear-gradient(135deg, #fc4a1a, #f7b733);
        color: white;
    }

    /* -- Sidebar Styles -- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }

    /* -- Learning Mode Banner -- */
    .learning-banner {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea44;
        border-radius: 12px;
        padding: 14px 18px;
        margin: 8px 0;
        font-size: 0.88rem;
        color: #b0b8d1;
    }

    /* -- Footer -- */
    .footer-text {
        text-align: center;
        color: #555;
        font-size: 0.75rem;
        padding: 1rem 0;
        border-top: 1px solid #ffffff10;
        margin-top: 2rem;
    }

    /* -- Stats Card -- */
    .stat-card {
        background: linear-gradient(135deg, #667eea15, #764ba215);
        border: 1px solid #667eea30;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 6px 0;
        text-align: center;
    }
    .stat-card .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-card .stat-label {
        font-size: 0.75rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------
# 3. KNOWLEDGE BASE LOADING
# ----------------------------------------------
# Path to the JSON knowledge base file
KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")


def load_knowledge_base() -> list:
    """Load FAQ data from the JSON file."""
    with open(KB_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def save_knowledge_base(data: list):
    """Save updated FAQ data back to the JSON file."""
    with open(KB_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ----------------------------------------------
# 4. SESSION STATE INITIALIZATION
# ----------------------------------------------
# Streamlit reruns the entire script on every interaction.
# Session state persists data between reruns.

# Chat history -- stores all messages for display
if "messages" not in st.session_state:
    st.session_state.messages = []

# Knowledge base -- loaded once, persists in memory
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = load_knowledge_base()

# Matching engine -- initialized once with the knowledge base
if "engine" not in st.session_state:
    st.session_state.engine = MatchingEngine(st.session_state.knowledge_base)

# Learning mode -- tracks if the bot is waiting for the user to teach it
# States: None, "waiting_for_answer"
if "learning_mode" not in st.session_state:
    st.session_state.learning_mode = None

# Stores the unanswered question while learning
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# Counter for learned Q&A pairs
if "learned_count" not in st.session_state:
    st.session_state.learned_count = 0


# ----------------------------------------------
# 5. HELPER FUNCTIONS
# ----------------------------------------------
def get_confidence_badge(score: float) -> str:
    """
    Generate an HTML badge showing the confidence level.
    Color-coded: green (high), yellow (medium), orange (low).
    """
    percentage = round(score * 100, 1)
    if score >= 0.5:
        css_class = "confidence-high"
    elif score >= 0.3:
        css_class = "confidence-medium"
    else:
        css_class = "confidence-low"

    return (
        f'<span class="confidence-badge {css_class}">'
        f"{percentage}% confidence</span>"
    )


def add_message(role: str, content: str):
    """Add a message to chat history and display it."""
    st.session_state.messages.append({"role": role, "content": content})


# ----------------------------------------------
# 6. SIDEBAR
# ----------------------------------------------
with st.sidebar:
    st.markdown("## Cypheron Technologies")
    st.markdown("##### Intelligent FAQ Assistant")
    st.markdown("---")

    # --- Stats ---
    total_faqs = len(st.session_state.knowledge_base)
    learned = st.session_state.learned_count

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""<div class="stat-card">
                <div class="stat-number">{total_faqs}</div>
                <div class="stat-label">Total FAQs</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="stat-card">
                <div class="stat-number">{learned}</div>
                <div class="stat-label">Learned</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- About Section ---
    st.markdown("### How It Works")
    st.markdown(
        """
        1. **Ask** any question about Cypheron Technologies
        2. **NLP Engine** preprocesses your text
        3. **TF-IDF** converts text to numerical vectors
        4. **Cosine Similarity** finds the best match
        5. **Self-Learning** -- teach me new answers!
        """
    )

    st.markdown("---")

    # --- Quick Questions ---
    st.markdown("### Try These Questions")
    quick_questions = [
        "What is Cypheron Technologies?",
        "Tell me about your products",
        "Who are your clients?",
        "Do you have a cybersecurity product?",
        "Are you hiring?",
    ]
    for question in quick_questions:
        if st.button(f"{question}", key=f"quick_{question}", use_container_width=True):
            st.session_state.quick_question = question
            st.rerun()

    st.markdown("---")

    # --- Clear Chat ---
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.learning_mode = None
        st.session_state.pending_question = None
        st.rerun()

    # --- Footer ---
    st.markdown(
        '<div class="footer-text">Built with Streamlit and NLP<br>'
        "CodeAlpha Internship Project</div>",
        unsafe_allow_html=True,
    )


# ----------------------------------------------
# 7. MAIN CHAT INTERFACE
# ----------------------------------------------

# --- Header ---
st.markdown(
    """<div class="main-header">
        <h1>Cypheron Technologies Chatbot</h1>
        <p>Ask me anything about Cypheron -- products, clients, careers and more</p>
    </div>""",
    unsafe_allow_html=True,
)

# --- Learning Mode Banner ---
if st.session_state.learning_mode == "waiting_for_answer":
    st.markdown(
        f"""<div class="learning-banner">
            <strong>Learning Mode Active</strong> -- I did not know the answer to:
            "<em>{st.session_state.pending_question}</em>"<br>
            Please type how I should respond, and I will remember it for next time.
        </div>""",
        unsafe_allow_html=True,
    )

# --- Display Chat History ---
# Loop through all stored messages and display them
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)


# ----------------------------------------------
# 8. HANDLE USER INPUT
# ----------------------------------------------

# Check if a quick question was clicked in the sidebar
user_input = None
if "quick_question" in st.session_state:
    user_input = st.session_state.quick_question
    del st.session_state.quick_question

# Chat input box at the bottom of the page
chat_input = st.chat_input("Type your question here...")
if chat_input:
    user_input = chat_input

# --- Process the input ---
if user_input:
    # Display user's message in the chat
    with st.chat_message("user"):
        st.markdown(user_input)
    add_message("user", user_input)

    # --- SELF-LEARNING MODE ---
    # If bot is waiting for the user to teach it a new answer
    if st.session_state.learning_mode == "waiting_for_answer":

        # The user's current input IS the suggested answer
        new_answer = user_input
        original_question = st.session_state.pending_question

        # Create a new FAQ entry
        new_faq = {
            "tag": f"learned_{len(st.session_state.knowledge_base)}",
            "question": original_question,
            "answer": new_answer,
        }

        # Add to knowledge base (in memory)
        st.session_state.knowledge_base.append(new_faq)

        # Save to JSON file (persistent storage)
        save_knowledge_base(st.session_state.knowledge_base)

        # Rebuild the TF-IDF index with the new data
        st.session_state.engine.rebuild_index(st.session_state.knowledge_base)

        # Update counter
        st.session_state.learned_count += 1

        # Exit learning mode
        st.session_state.learning_mode = None
        st.session_state.pending_question = None

        # Confirm to the user
        success_msg = (
            f"**Thank you for teaching me!** I have learned a new response.\n\n"
            f"**Question:** *\"{original_question}\"*\n\n"
            f"**Answer:** *\"{new_answer}\"*\n\n"
            f"I will remember this for next time."
        )
        with st.chat_message("assistant"):
            st.markdown(success_msg)
        add_message("assistant", success_msg)
        st.rerun()

    else:
        # --- NORMAL MODE: Find best matching FAQ ---
        result = st.session_state.engine.find_best_match(user_input)

        if result["matched"]:
            # -- Match Found --
            confidence_badge = get_confidence_badge(result["confidence"])
            response = f'{result["answer"]}\n\n{confidence_badge}'

            with st.chat_message("assistant"):
                st.markdown(response, unsafe_allow_html=True)
            add_message("assistant", response)

        else:
            # -- No Match Found: Activate Self-Learning --
            apology_msg = (
                "I am sorry, I do not have an answer for that yet.\n\n"
                "But I can **learn** from you! Could you please tell me -- "
                "**how should I respond to this question in the future?**\n\n"
                "*Just type your suggested answer below, and I will remember it.*"
            )
            with st.chat_message("assistant"):
                st.markdown(apology_msg)
            add_message("assistant", apology_msg)

            # Enter learning mode
            st.session_state.learning_mode = "waiting_for_answer"
            st.session_state.pending_question = user_input
            st.rerun()
