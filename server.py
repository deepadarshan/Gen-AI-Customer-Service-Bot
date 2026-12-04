"""
Flask API Server for Nullclass Chatbot — bridges the React frontend with the Python RAG engine.
"""

import os
import sys
import json
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, request, jsonify
from flask_cors import CORS
from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever
from bot.chat_engine import ChatEngine
from bot.logger import ChatLogger

app = Flask(__name__)
CORS(app)

# ──── Global instances ────────────────────────────────────────────────────────
kb = KnowledgeBase()
kb.load_dataset()
kb.build_tfidf()

# Try FAISS load
try:
    if not kb.load_faiss_index():
        kb.build_faiss_index(force=True)
except Exception:
    pass

logger = ChatLogger()
engine = ChatEngine(kb, logger=logger)


@app.route("/api/status", methods=["GET"])
def get_status():
    """Return system status and knowledge base statistics."""
    meta_path = config.INDEX_DIR / "metadata.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    return jsonify({
        "is_online": config.IS_ONLINE,
        "provider": config.LLM_PROVIDER,
        "chat_model": config.CHAT_MODEL,
        "embed_model": config.EMBED_MODEL,
        "faq_count": len(kb.df),
        "similarity_threshold": config.SIMILARITY_THRESHOLD,
        "top_k": config.TOP_K,
        "faiss_loaded": kb.faiss_loaded,
        "index_metadata": meta
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    """Process a user query through the full RAG pipeline."""
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field"}), 400

    user_message = data["message"].strip()
    threshold = data.get("threshold", config.SIMILARITY_THRESHOLD)
    top_k = data.get("top_k", config.TOP_K)

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Execute the RAG pipeline
    stream_gen, sources, rewritten, score = engine.execute_rag_pipeline(
        user_message,
        threshold=threshold,
        top_k=top_k
    )

    # Collect stream into full response
    full_response = "".join(stream_gen)

    return jsonify({
        "response": full_response,
        "sources": sources,
        "rewritten_query": rewritten,
        "top_score": score,
        "mode": "online" if config.IS_ONLINE else "offline"
    })


@app.route("/api/reset", methods=["POST"])
def reset_chat():
    """Reset conversation memory."""
    engine.reset_memory()
    return jsonify({"status": "ok", "message": "Conversation memory cleared."})


@app.route("/api/rebuild", methods=["POST"])
def rebuild_kb():
    """Rebuild the knowledge base and FAISS index."""
    try:
        kb.load_dataset()
        kb.build_tfidf()
        kb.build_faiss_index(force=True)
        return jsonify({"status": "ok", "message": "Knowledge base rebuilt successfully.", "faq_count": len(kb.df)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/search", methods=["POST"])
def search():
    """Direct retrieval search without LLM generation."""
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query' field"}), 400

    query = data["query"].strip()
    top_k = data.get("top_k", config.TOP_K)
    threshold = data.get("threshold", config.SIMILARITY_THRESHOLD)

    retriever = Retriever(kb)
    matches, is_confident = retriever.retrieve(query, top_k=top_k, threshold=threshold)

    return jsonify({
        "matches": matches,
        "is_confident": is_confident,
        "query": query
    })


@app.route("/api/dataset", methods=["GET"])
def get_dataset():
    """Return the FAQ dataset for display in the UI."""
    if kb.df.empty:
        return jsonify({"entries": []})

    entries = []
    for i, row in kb.df.iterrows():
        entries.append({
            "index": int(i),
            "prompt": row["prompt"],
            "response": row["response"]
        })
    return jsonify({"entries": entries, "total": len(entries)})


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """Submit feedback for the last interaction."""
    data = request.get_json()
    feedback = data.get("feedback", "none")
    logger.update_last_feedback(feedback)
    return jsonify({"status": "ok"})


@app.route("/api/example-questions", methods=["GET"])
def example_questions():
    """Return preset example questions."""
    questions = [
        "Do you provide any virtual internship?",
        "Do we have an EMI option?",
        "Can I use Power BI on Mac?",
        "I have never done programming in my life. Can I take this course?",
        "Will this project and internship guarantee me a job?",
        "What are the prerequisites for this course?",
        "How can I contact the instructors for doubts?",
        "What kind of skills can I expect to learn?"
    ]
    return jsonify({"questions": questions})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Nullclass Chatbot API Server")
    print(f"  Mode: {'Online (' + config.LLM_PROVIDER.upper() + ' RAG)' if config.IS_ONLINE else 'Offline (TF-IDF + LSA)'}")
    print(f"  FAQ Entries: {len(kb.df)}")
    print(f"  FAISS Loaded: {kb.faiss_loaded}")
    print("=" * 60)
    print("  → API running at http://localhost:5000")
    print("  → Frontend at http://localhost:5173")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
