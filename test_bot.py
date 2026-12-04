"""Quick offline test — no OpenAI key needed. Uses TF-IDF retrieval."""
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever

kb = KnowledgeBase()
kb.load_dataset()   # load CSV
kb.build_tfidf()    # build TF-IDF index (offline, no API key needed)
r = Retriever(kb)

queries = [
    "Do you provide virtual internship?",
    "Can I pay in EMI?",
    "Does Power BI work on Mac?",
    "What is the weather today?",       # out-of-scope
    "Will I get a job after this course?",
    "What are the prerequisites?",
]

print("=" * 65)
print("  NULLCLASS BOT — Offline Retrieval Test")
print("=" * 65)
for q in queries:
    results, is_confident = r.retrieve(q)
    print(f"\nQ: {q}")
    if results and is_confident:
        score = results[0].get("score", 0)
        ans   = results[0]["response"][:120]
        print(f"A (score={score:.3f}, confident={is_confident}): {ans}...")
    elif results:
        score = results[0].get("score", 0)
        print(f"A (score={score:.3f}, LOW CONFIDENCE — out of scope)")
    else:
        print("A: [No relevant match — out of scope]")
print("\n" + "=" * 65)
print("Test complete. Run 'streamlit run app.py' for the full UI.")
