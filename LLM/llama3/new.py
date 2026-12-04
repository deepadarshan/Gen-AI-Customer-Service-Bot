import os
import sys
from pathlib import Path
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY", "")
base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

st.set_page_config(page_title="Data Science Assistant (Groq)", page_icon="🔬")
st.title("🔬 Data Science Assistant (Powered by Groq)")

system_instruction = (
    "You are an expert in data science and a helpful assistant. "
    "Your task is to provide clear, concise, and easy-to-understand responses to user queries. "
    "Always be polite, encouraging, and patient, especially with beginners. "
    "Ensure that your explanations are step-by-step and avoid using jargon unless it is explained in simple terms. "
    "Provide examples wherever possible to illustrate concepts."
)

input_text = st.text_input("Search the topic you want 🙌", placeholder="e.g. What is gradient descent?")

if input_text:
    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        with st.spinner("Generating answer..."):
            response = client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": f"Question: {input_text}"}
                ],
                temperature=0.3
            )
            st.markdown(response.choices[0].message.content)
    except Exception as e:
        st.error(f"Error: {e}")
