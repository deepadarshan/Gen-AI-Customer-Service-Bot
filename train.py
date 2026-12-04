"""
Full Training and Knowledge Base Builder Script for Nullclass Customer Service Chatbot.
Completely trains/indexes both:
1. The RAG FAISS Vector Database & TF-IDF Knowledge Base (from faq_dataset.csv)
2. The NLP Intent Classification Neural Network / Classifier (from NLP/NLP_bot/Data/intents.json)
"""

import os
import sys
import json
import pickle
from pathlib import Path

# Fix Windows console encoding for UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever


def train_rag_knowledge_base():
    print("=" * 70)
    print(" [*] STEP 1: TRAINING / BUILDING RAG VECTOR DATABASE (FAISS & TF-IDF)")
    print("=" * 70)

    kb = KnowledgeBase()
    df = kb.load_dataset()
    print(f" [+] Loaded FAQ dataset from: {kb.csv_path}")
    print(f" [+] Total FAQ entries: {len(df)}")
    print(f" [+] Columns: {list(df.columns)}")

    print("\n [+] Building TF-IDF & dense semantic vector representations...")
    kb.build_tfidf()

    mode_str = "Online (OpenAI)" if config.IS_ONLINE else "Local Dense Semantic (LSA + FAISS)"
    print(f" [+] Building FAISS vector index [Mode: {mode_str}]...")
    success = kb.build_faiss_index(force=True)

    if success:
        print(f" [OK] FAISS Index saved to: {kb.index_dir / 'index.faiss'}")
        print(f" [OK] Metadata saved to:    {kb.index_dir / 'metadata.json'}")
        print(f" [OK] Dataframe saved to:   {kb.index_dir / 'df.pkl'}")
    else:
        print(" [Warning] FAISS build returned False, using TF-IDF.")

    # Validation
    retriever = Retriever(kb)
    test_queries = [
        ("Do you provide virtual internship?", True),
        ("Can I pay in EMI?", True),
        ("Does Power BI work on Mac?", True),
        ("What are the prerequisites for this course?", True),
        ("Will I get a job after this bootcamp?", True),
        ("What is the weather in New York?", False),
        ("Who won the FIFA World Cup?", False),
    ]

    print("\n" + "-" * 70)
    print("  VERIFYING TRAINED RETRIEVER ON BENCHMARK QUERIES")
    print("-" * 70)

    passed = 0
    for q, should_be_confident in test_queries:
        matches, is_confident = retriever.retrieve(q, top_k=3, threshold=config.SIMILARITY_THRESHOLD)
        score = matches[0]["score"] if matches else 0.0
        matched_prompt = matches[0]["prompt"][:40] if matches else "N/A"
        status = "CONFIDENT" if is_confident else "OUT-OF-SCOPE"

        is_correct = (is_confident == should_be_confident)
        mark = "[PASS]" if is_correct else "[FAIL]"
        if is_correct:
            passed += 1

        print(f" {mark} Q: {q:<45} | Score: {score:.3f} | [{status}] -> {matched_prompt}")

    print("-" * 70)
    print(f" Benchmark accuracy: {passed}/{len(test_queries)} ({passed/len(test_queries)*100:.1f}%)")
    return kb


def train_nlp_bot_model():
    print("\n" + "=" * 70)
    print(" [*] STEP 2: TRAINING NLP INTENT CLASSIFICATION MODEL")
    print("=" * 70)

    nlp_bot_dir = PROJECT_ROOT / "NLP" / "NLP_bot"
    intents_path = nlp_bot_dir / "Data" / "intents.json"

    if not intents_path.exists():
        print(f" [Skip] Intents file not found at: {intents_path}")
        return

    with open(intents_path, "r", encoding="utf-8") as f:
        intents = json.load(f)

    words = []
    classes = []
    documents = []

    import re
    def simple_tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            token_list = simple_tokenize(pattern)
            words.extend(token_list)
            documents.append((token_list, intent["tag"]))
            if intent["tag"] not in classes:
                classes.append(intent["tag"])

    words = sorted(list(set(words)))
    classes = sorted(list(set(classes)))

    print(f" [+] Loaded {len(documents)} training documents across {len(classes)} intent classes.")
    print(f" [+] Total vocabulary words: {len(words)}")

    # Save words and classes
    with open(nlp_bot_dir / "words.pkl", "wb") as f:
        pickle.dump(words, f)
    with open(nlp_bot_dir / "classes.pkl", "wb") as f:
        pickle.dump(classes, f)

    # Build Bag-of-Words dataset
    training = []
    output_empty = [0] * len(classes)

    for doc in documents:
        bag = [1 if w in doc[0] else 0 for w in words]
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        training.append(bag + output_row)

    training = np.array(training)
    train_x = training[:, :len(words)]
    train_y = training[:, len(words):]

    # Train Neural Network (MLPClassifier)
    try:
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=42)
        y_labels = [classes.index(doc[1]) for doc in documents]
        clf.fit(train_x, y_labels)

        model_pkl = nlp_bot_dir / "chatbot_model.pkl"
        with open(model_pkl, "wb") as f:
            pickle.dump(clf, f)
        print(f" [OK] Trained MLP Classifier model and saved to: {model_pkl}")
        print(" [OK] Words and Classes saved to words.pkl, classes.pkl")
    except Exception as e:
        print(f" [Warning] Could not train MLPClassifier: {e}")

    print(" [OK] Done training NLP Bot!")


def main():
    print("\n" + "#" * 70)
    print("      NULLCLASS CHATBOT COMPLETE TRAINING SUITE")
    print("#" * 70 + "\n")

    train_rag_knowledge_base()
    train_nlp_bot_model()

    print("\n" + "=" * 70)
    print(" ALL CHATBOT MODELS & VECTOR STORES ARE FULLY TRAINED!")
    print(" - To start the modern Web Chat UI:  streamlit run app.py")
    print(" - To test offline retrieval:         python test_bot.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
