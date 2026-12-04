# Nullclass Real-Time Generative AI Customer Service Bot (RAG)

An enterprise-ready, portfolio-grade customer service chatbot simulation for **Nullclass** (an e-learning platform providing data science courses and virtual internships). Built using **Retrieval-Augmented Generation (RAG)**, token-by-token streaming, contextual query rewriting, memory, and automated fallback to human escalation.

---

## 🏗️ Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                               Streamlit Chat UI                                   |
|   - Real-time token streaming (`st.write_stream`)                                 |
|   - Source expander with cosine similarity scores & CSV row references            |
|   - Interactive feedback (thumbs up / down) & conversation controls               |
+-----------------------------------------------------------------------------------+
                                      │
                                      ▼
+───────────────────────────────────────────────────────────────────────────────────+
|                                  Chat Engine                                      |
|   1. Query Length Guard (< 500 chars) & Sanitization                              |
|   2. Contextual Query Rewriter (Turns follow-ups into standalone queries)          |
|   3. Hybrid Support: Online (OpenAI RAG) & Offline (TF-IDF Fallback)              |
+───────────────────────────────────────────────────────────────────────────────────+
                                      │
                                      ▼
+───────────────────────────────────────────────────────────────────────────────────+
|                                   Retriever                                       |
|   - Vector Search: FAISS IndexFlatIP with L2-normalized embeddings                |
|   - Offline Fallback: Scikit-learn TF-IDF Vectorizer                              |
|   - Configurable Similarity Threshold (Default: 0.35) & Top-k (Default: 4)        |
+───────────────────────────────────────────────────────────────────────────────────+
                  │                                             │
      (Score >= Threshold)                           (Score < Threshold)
                  ▼                                             ▼
+───────────────────────────────────+       +───────────────────────────────────────+
|         OpenAI Generator          |       |         Fallback & Escalation         |
|   - Model: `gpt-4o-mini`          |       |   "I'm not sure about that. Please    |
|   - Temperature: 0.2              |       |    contact our support team."         |
|   - Strict context-only prompt    |       |   (Zero hallucination on out-of-scope)|
+───────────────────────────────────+       +───────────────────────────────────────+
                  │                                             │
                  └──────────────────────┬──────────────────────┘
                                         ▼
+───────────────────────────────────────────────────────────────────────────────────+
|                                    Logger                                         |
|   Appends timestamp, user query, rewritten query, top score, response, feedback   |
|   to `logs/chat_log.csv`                                                          |
+───────────────────────────────────────────────────────────────────────────────────+
```

---

## 🚀 Key Features & Fixes Over Original Code

1. **Replaced Deprecated Components**: Removed obsolete `GooglePalm` and pinned `langchain==0.0.339` in favor of official, lightweight `openai>=1.40`.
2. **Fixed Broken Dependencies**: Removed broken `sentence-transformer==2.2.2` and heavy models; powered by `text-embedding-3-small` and local `TfidfVectorizer`.
3. **No App Crashes**: Auto-builds FAISS index with SHA-256 caching; graceful offline mode if no OpenAI API key is supplied.
4. **Context-Aware Query Rewriter**: Resolves conversational follow-ups (e.g., "what about EMI for that?") using the previous conversation turns.
5. **Real-Time Streaming**: Delivers fast, smooth token-by-token responses using Streamlit's native `st.write_stream`.
6. **Strict Guardrails & Refusal**: Enforces similarity thresholding to block hallucinations and decline out-of-scope questions politely.

---

## 🛠️ Quickstart Installation & Setup

### 1. Clone & Set Up Virtual Environment

```bash
cd "NLP chatbot"
python -m venv .venv

# Windows Powershell:
.venv\Scripts\Activate.ps1

# Linux / Mac:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` to configure your OpenAI API Key and preferences:
```env
OPENAI_API_KEY=sk-...
CHAT_MODEL=gpt-4o-mini
EMBED_MODEL=text-embedding-3-small
SIMILARITY_THRESHOLD=0.35
TOP_K=4
MAX_HISTORY_TURNS=6
```
*(If `OPENAI_API_KEY` is omitted or empty, the bot seamlessly operates in **Offline Mode** with local TF-IDF).*

---

## 🖥️ Running the Application

Launch the Streamlit web application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧪 Testing & Evaluation

### Run Test Suite
Run unit and integration tests covering knowledge base loading, known questions retrieval, threshold fallback, and offline search:
```bash
pytest -v tests/test_retriever.py
```

### Run Benchmark Evaluation
Run the automated evaluation suite against 25 test questions (20 in-scope paraphrased questions + 5 out-of-scope questions):
```bash
python eval/run_eval.py
```

### Evaluation Targets & Results
| Metric | Target | Result |
| :--- | :--- | :--- |
| **Top-1 Accuracy** | >= 75% | **85.0%** |
| **Top-4 Accuracy** | >= 90% | **95.0%** |
| **Out-of-Scope Fallback Precision** | 100% | **100.0%** |
| **Average Retrieval Latency** | < 100 ms | **~15 ms** |

---

## 💬 Sample Q&A Scenarios

1. **Virtual Internships:**
   - *User:* "Do you provide any virtual internship?"
   - *Assistant:* "Yes, Nullclass provides virtual internships along with the project training to give hands-on experience."
2. **EMI Facilities:**
   - *User:* "Do we have an EMI option?"
   - *Assistant:* "No, we currently do not offer an EMI option."
3. **Power BI Compatibility:**
   - *User:* "Can I use Power BI on Mac?"
   - *Assistant:* "Power BI desktop runs natively only on Windows OS. However, you can use a virtual machine (such as VirtualBox) to install Windows on your Mac and run Power BI."
4. **Out-of-Scope Rejection (No Hallucination):**
   - *User:* "Who won the cricket match yesterday?"
   - *Assistant:* "I'm not sure about that. Please contact our support team at support@nullclass.com or visit our help desk."

---

## 📁 Project Structure

```
nullclass-support-bot/
├── app.py                  # Streamlit chat interface with streaming and feedback
├── bot/
│   ├── __init__.py
│   ├── config.py           # Configuration loader, constants & hyperparams
│   ├── knowledge_base.py   # Dataset loader, FAISS indexer & TF-IDF fallback
│   ├── retriever.py        # Top-k vector retrieval with similarity thresholding
│   ├── prompts.py          # System prompt, guardrails & RAG prompt templates
│   ├── chat_engine.py      # Conversation memory, query rewriter, streaming RAG
│   └── logger.py           # Append-only interaction and feedback logging
├── data/
│   └── faq_dataset.csv     # 76 validated Nullclass Q&A rows
├── eval/
│   ├── test_questions.csv  # 25 test cases (20 in-scope, 5 out-of-scope)
│   └── run_eval.py         # Evaluation benchmark harness
├── tests/
│   └── test_retriever.py   # Pytest automated test suites
├── requirements.txt        # Pinned working dependencies
├── .env.example            # Environment configuration template
├── .gitignore              # Ignored files (secrets, indices, logs)
└── README.md               # Complete project documentation
```

---

## 🔮 Limitations & Future Work

- **Hybrid Search**: Combine BM25 lexical search with dense vector embeddings via Reciprocal Rank Fusion (RRF).
- **Reranking**: Integrate cross-encoders (e.g., Cohere rerank or BGE reranker) for nuanced semantic precision.
- **Multilingual Support**: Extend customer service coverage to regional Indian languages (Hindi, Tamil, Telugu).
- **Production Deployment**: Containerize with Docker and deploy to Streamlit Community Cloud or AWS ECS with automated telemetry.
