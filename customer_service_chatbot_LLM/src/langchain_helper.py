import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add project root to sys.path
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
PROJECT_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever

vectordb_file_path = PROJECT_ROOT / "faiss_index"


def create_vector_db():
    """Load FAQ dataset and build FAISS vector database + TF-IDF knowledge base."""
    # Find dataset
    csv_candidates = [
        REPO_ROOT / "dataset" / "dataset.csv",
        PROJECT_ROOT / "data" / "faq_dataset.csv",
        PROJECT_ROOT / "faq_dataset.csv"
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), csv_candidates[0])
    
    print(f"Loading dataset from: {csv_path}")
    kb = KnowledgeBase(csv_path=csv_path, index_dir=vectordb_file_path)
    kb.load_dataset()
    kb.build_faiss_index(force=True)
    print("Vector database successfully built and saved to:", vectordb_file_path)
    return kb


def get_qa_chain():
    """Returns a callable QA chain compatible with original main.py."""
    csv_candidates = [
        REPO_ROOT / "dataset" / "dataset.csv",
        PROJECT_ROOT / "data" / "faq_dataset.csv",
        PROJECT_ROOT / "faq_dataset.csv"
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), csv_candidates[0])
    kb = KnowledgeBase(csv_path=csv_path, index_dir=vectordb_file_path)
    
    if not kb.load_faiss_index():
        create_vector_db()
        kb.load_faiss_index()

    retriever = Retriever(kb)

    class QAChain:
        def __call__(self, inputs):
            if isinstance(inputs, dict):
                query = inputs.get("query", "")
            else:
                query = str(inputs)

            matches, is_confident = retriever.retrieve(query)
            if not matches or not is_confident:
                return {
                    "result": "I'm not sure about that. Please contact our support team at support@nullclass.com.",
                    "source_documents": []
                }
            return {
                "result": matches[0]["response"],
                "source_documents": matches
            }

    return QAChain()


if __name__ == "__main__":
    create_vector_db()
    chain = get_qa_chain()
    print("\n--- Test Query ---")
    res = chain("Do you provide virtual internship?")
    print("Result:", res["result"])
