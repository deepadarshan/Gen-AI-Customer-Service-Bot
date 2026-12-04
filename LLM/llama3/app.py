import os
import sys
from pathlib import Path
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

# Set page config
st.set_page_config(
    page_title="Groq AI Chatbot",
    page_icon="⚡",
    layout="wide"
)

# Load environment variables from project root .env if present
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# Sidebar Configuration
with st.sidebar:
    st.title("⚡ Groq Engine Settings")
    st.caption("Powered by Groq Ultra-Fast LPU Inference")

    api_key = st.text_input(
        "Groq API Key",
        value=DEFAULT_API_KEY,
        type="password",
        help="Enter your Groq Cloud API key (starts with gsk_)"
    )

    available_models = [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "allam-2-7b"
    ]
    model_choice = st.selectbox(
        "Choose Model",
        options=available_models,
        index=0,
        help="Fast open-weight models hosted on Groq"
    )

    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    max_tokens = st.slider("Max Tokens", min_value=128, max_value=4096, value=1024, step=128)

    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful, smart, and friendly AI assistant.",
        height=100
    )

    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "How can I help you today?"}
        ]
        st.rerun()

st.title("💬 Groq Ultra-Fast Chatbot")
st.caption(f"Currently active model: **{model_choice}**")

# Initialize client
client = None
if api_key:
    try:
        client = OpenAI(api_key=api_key, base_url=DEFAULT_BASE_URL)
    except Exception as e:
        st.error(f"Failed to initialize Groq client: {e}")

# Initialize session messages
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "How can I help you today?"}
    ]

# Render Message History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.write(msg["content"])


# Streaming Generator
def generate_response(prompt_text: str):
    if not client:
        yield "⚠️ Groq API key is missing or invalid. Please check the sidebar settings."
        return

    # Build messages with system prompt + chat history
    conversation = [{"role": "system", "content": system_prompt}]
    for msg in st.session_state.messages:
        conversation.append({"role": msg["role"], "content": msg["content"]})

    try:
        response = client.chat.completions.create(
            model=model_choice,
            messages=conversation,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )

        full_response = ""
        for chunk in response:
            delta = chunk.choices[0].delta.content or ""
            full_response += delta
            yield delta

        st.session_state["full_message"] = full_response
    except Exception as err:
        error_msg = f"\n\n⚠️ Error communicating with Groq API: {str(err)}"
        yield error_msg
        st.session_state["full_message"] = error_msg


# Chat Input
if prompt := st.chat_input("Type your message here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        response_text = st.write_stream(generate_response(prompt))

    st.session_state.messages.append({
        "role": "assistant",
        "content": st.session_state.get("full_message", response_text)
    })
