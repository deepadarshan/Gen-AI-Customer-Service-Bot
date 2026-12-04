import streamlit as st
import time
from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.chat_engine import ChatEngine
from bot.logger import ChatLogger
from bot.prompts import OFFLINE_BANNER

# 1. Page Configuration
st.set_page_config(
    page_title="Nullclass Support Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for sleek and polished styling
st.markdown("""
<style>
    /* Clean container styling */
    .stChatFloatingInputContainer {
        padding-bottom: 20px;
    }
    .badge-offline {
        display: inline-block;
        padding: 4px 10px;
        background-color: #fef3c7;
        color: #92400e;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
        border: 1px solid #fde68a;
    }
    .badge-online {
        display: inline-block;
        padding: 4px 10px;
        background-color: #d1fae5;
        color: #065f46;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
        border: 1px solid #a7f3d0;
    }
    .source-box {
        font-size: 0.85rem;
        border-left: 3px solid #6366f1;
        padding-left: 8px;
        margin-top: 6px;
        color: #4b5563;
    }
</style>
""", unsafe_allow_html=True)


# 3. Initialize Cached KnowledgeBase & Engine in Session
@st.cache_resource(show_spinner=False)
def get_knowledge_base():
    kb = KnowledgeBase()
    kb.load_dataset()
    try:
        if not kb.load_faiss_index():
            kb.build_faiss_index(force=False)
    except Exception:
        kb.build_tfidf()
    return kb


# Initialize components
kb = get_knowledge_base()

if "chat_logger" not in st.session_state:
    st.session_state.chat_logger = ChatLogger()

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = ChatEngine(kb, logger=st.session_state.chat_logger)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am Nullclass Support Assistant. How can I help you today with our data science courses, EMI, prerequisites, or virtual internships?",
            "sources": []
        }
    ]

# Preset quick questions
EXAMPLE_QUESTIONS = [
    "Do you provide any virtual internship?",
    "Do we have an EMI option?",
    "Can I use Power BI on Mac?",
    "I have never done programming in my life. Can I take this course?",
    "Will this project and internship guarantee me a job?",
    "Who won the cricket match yesterday?"
]

# 4. Sidebar Controls
with st.sidebar:
    st.title("🎓 Nullclass Support")
    st.markdown("Automated AI Customer Service Bot built with **Retrieval-Augmented Generation (RAG)**.")

    st.markdown("---")
    st.subheader("System Status")

    provider_title = config.LLM_PROVIDER.upper() if config.IS_ONLINE else "OFFLINE"
    mode_badge = (
        f'<span class="badge-online">🟢 Online Mode ({provider_title} RAG)</span>'
        if config.IS_ONLINE
        else '<span class="badge-offline">🟠 Offline Mode (TF-IDF Fallback)</span>'
    )
    st.markdown(mode_badge, unsafe_allow_html=True)

    st.write(f"**Provider:** `{config.LLM_PROVIDER.title()}`")
    st.write(f"**Chat Model:** `{config.CHAT_MODEL}`")
    st.write(f"**Embedding:** `{config.EMBED_MODEL}`")
    st.write(f"**FAQ Entries:** `{len(kb.df)} verified Q&As`")

    st.markdown("---")
    st.subheader("Controls")

    # Hyperparameter tuning in sidebar
    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.10,
        max_value=0.90,
        value=config.SIMILARITY_THRESHOLD,
        step=0.05,
        help="Questions below this score trigger the polite fallback/escalation."
    )

    top_k = st.slider(
        "Top-K Documents",
        min_value=1,
        max_value=8,
        value=config.TOP_K,
        step=1
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_engine.reset_memory()
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Hello! I am Nullclass Support Assistant. How can I help you today?",
                    "sources": []
                }
            ]
            st.rerun()

    with col2:
        if st.button("🔄 Rebuild KB", use_container_width=True):
            with st.spinner("Rebuilding Knowledge Base..."):
                kb.build_faiss_index(force=True) if config.IS_ONLINE else kb.build_tfidf()
                st.success("Knowledge Base refreshed!")
                time.sleep(1)
                st.rerun()

    st.markdown("---")
    st.subheader("💡 Example Questions")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, key=f"ex_{q}", use_container_width=True):
            st.session_state.preset_prompt = q
            st.rerun()

# 5. Header and Offline Notification
st.title("🎓 Nullclass Student Support Assistant")
st.caption("Ask questions regarding courses, EMI options, internships, job assistance, Power BI, Excel, or SQL.")

if not config.IS_ONLINE:
    st.info(OFFLINE_BANNER)

# 6. Display Chat History
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # If sources are present, show expander
        if msg.get("sources"):
            with st.expander("🔍 View Retrieved Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **FAQ:** {s['prompt']}")
                    st.markdown(f"  **Score:** `{s['score']:.3f}` | **Source:** `{s['source']}`")

        # Feedback buttons for assistant replies (except initial greeting)
        if msg["role"] == "assistant" and i > 0:
            fb_col1, fb_col2, _ = st.columns([1, 1, 12])
            with fb_col1:
                if st.button("👍", key=f"thumb_up_{i}"):
                    st.session_state.chat_logger.update_last_feedback("helpful")
                    st.toast("Thank you for your feedback!")
            with fb_col2:
                if st.button("👎", key=f"thumb_down_{i}"):
                    st.session_state.chat_logger.update_last_feedback("not_helpful")
                    st.toast("Thank you for the feedback. We will improve our knowledge base.")

# 7. Chat Input Handling
preset_val = st.session_state.pop("preset_prompt", None)
user_prompt = st.chat_input("Ask a question about our courses, internships, or technical doubts...")

prompt_to_process = preset_val if preset_val else user_prompt

if prompt_to_process:
    # 1. Render user message
    st.session_state.messages.append({"role": "user", "content": prompt_to_process, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt_to_process)

    # 2. Run Chat Engine pipeline
    with st.chat_message("assistant"):
        stream_gen, sources, rewritten, score = st.session_state.chat_engine.execute_rag_pipeline(
            prompt_to_process,
            threshold=threshold,
            top_k=top_k
        )

        # Stream response token-by-token
        full_response = st.write_stream(stream_gen)

        # Render sources expander under answer
        if sources:
            with st.expander("🔍 View Retrieved Sources"):
                for s in sources:
                    st.markdown(f"- **FAQ:** {s['prompt']}")
                    st.markdown(f"  **Score:** `{s['score']:.3f}` | **Source:** `{s['source']}`")

    # 3. Save assistant message to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources
    })
