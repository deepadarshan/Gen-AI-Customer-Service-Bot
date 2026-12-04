import sys
import time
from pathlib import Path

# Add project root to path for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever


def run_evaluation():
    eval_csv = Path(__file__).resolve().parent / "test_questions.csv"
    if not eval_csv.exists():
        print(f"Error: {eval_csv} not found.")
        return

    df_test = pd.read_csv(eval_csv)
    print(f"Loaded {len(df_test)} test evaluation questions.")

    kb = KnowledgeBase()
    kb.load_dataset()
    if config.IS_ONLINE:
        try:
            kb.build_faiss_index(force=False)
        except Exception:
            kb.build_tfidf()
    else:
        kb.build_tfidf()

    retriever = Retriever(kb)

    total_in_scope = 0
    top1_correct = 0
    top4_correct = 0

    total_out_of_scope = 0
    fallback_triggered = 0

    latencies = []

    print("\nRunning Evaluation...\n" + "-" * 60)

    for idx, row in df_test.iterrows():
        query = str(row["test_query"]).strip()
        expected = str(row["expected_prompt"]).strip()
        is_oos = bool(row["is_out_of_scope"])

        start_time = time.time()
        matches, is_confident = retriever.retrieve(query, top_k=config.TOP_K, threshold=config.SIMILARITY_THRESHOLD)
        elapsed = (time.time() - start_time) * 1000
        latencies.append(elapsed)

        if is_oos:
            total_out_of_scope += 1
            # Fallback is triggered if not confident or best score < threshold
            if not is_confident or (matches and matches[0]["score"] < config.SIMILARITY_THRESHOLD):
                fallback_triggered += 1
                status = "PASS (Fallback Triggered)"
            else:
                status = f"FAIL (Score {matches[0]['score']:.2f} >= Threshold)"
            print(f"[{idx+1:02d}] [OOS] {query[:40]}... -> {status}")
        else:
            total_in_scope += 1
            prompts = [m["prompt"].strip() for m in matches]
            t1 = len(prompts) > 0 and (expected.lower() in prompts[0].lower() or prompts[0].lower() in expected.lower())
            t4 = any(expected.lower() in p.lower() or p.lower() in expected.lower() for p in prompts)

            if t1:
                top1_correct += 1
            if t4:
                top4_correct += 1

            status = "PASS (Top-1)" if t1 else ("PASS (Top-4)" if t4 else "FAIL")
            print(f"[{idx+1:02d}] [IN]  {query[:40]}... -> {status}")

    top1_acc = (top1_correct / total_in_scope * 100) if total_in_scope else 0
    top4_acc = (top4_correct / total_in_scope * 100) if total_in_scope else 0
    oos_precision = (fallback_triggered / total_out_of_scope * 100) if total_out_of_scope else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    print("-" * 60)
    print("EVALUATION RESULTS SUMMARY:")
    print(f"Total Questions Evaluated    : {len(df_test)}")
    print(f"In-Scope Questions           : {total_in_scope}")
    print(f"Top-1 Retrieval Accuracy     : {top1_acc:.1f}%")
    print(f"Top-4 Retrieval Accuracy     : {top4_acc:.1f}% (Target: >= 90%)")
    print(f"Out-of-Scope Precision       : {oos_precision:.1f}% ({fallback_triggered}/{total_out_of_scope})")
    print(f"Average Latency              : {avg_latency:.2f} ms")
    print("-" * 60)


if __name__ == "__main__":
    run_evaluation()
