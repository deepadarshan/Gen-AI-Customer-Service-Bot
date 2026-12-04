import pytest
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever
from bot import config


@pytest.fixture(scope="module")
def kb():
    """Initializes KnowledgeBase with dataset."""
    instance = KnowledgeBase()
    instance.load_dataset()
    instance.build_tfidf()
    return instance


@pytest.fixture(scope="module")
def retriever(kb):
    return Retriever(kb)


def test_kb_builds_and_loads(kb):
    """Test that knowledge base loads rows correctly."""
    assert not kb.df.empty
    assert len(kb.df) >= 70
    assert "prompt" in kb.df.columns
    assert "response" in kb.df.columns


def test_retriever_known_questions(retriever):
    """Test retriever returns top match for 5 known questions."""
    test_cases = [
        ("Do you provide any virtual internship?", "internship"),
        ("Do we have an EMI option?", "emi"),
        ("Does Power BI work in Mac OS/Ubuntu?", "mac"),
        ("Why should I trust Nullclass?", "trust"),
        ("Does this bootcamp have lifetime access?", "lifetime")
    ]

    for question, keyword in test_cases:
        matches, is_confident = retriever.retrieve(question, top_k=4, threshold=0.10)
        assert len(matches) > 0
        assert is_confident is True
        combined_text = (matches[0]["prompt"] + " " + matches[0]["response"]).lower()
        assert keyword in combined_text


def test_threshold_fallback(retriever):
    """Test out-of-scope query triggers fallback when threshold is enforced."""
    oos_query = "Who won the premier league football tournament yesterday?"
    matches, is_confident = retriever.retrieve(oos_query, top_k=4, threshold=0.35)
    # The score should be below 0.35 threshold or is_confident should be False
    assert is_confident is False


def test_offline_mode_returns_response(kb):
    """Test that TF-IDF search returns non-empty result and valid score."""
    results = kb.search_tfidf("Power BI Mac", top_k=2)
    assert len(results) == 2
    assert "VirtualBox" in results[0]["response"] or "Power BI" in results[0]["prompt"]
    assert results[0]["score"] > 0.0
