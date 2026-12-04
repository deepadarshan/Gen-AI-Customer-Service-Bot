import pytest
from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.chat_engine import ChatEngine


def test_groq_config():
    assert config.LLM_PROVIDER == "groq"
    assert config.IS_ONLINE is True
    assert config.ACTIVE_API_KEY.startswith("gsk_")
    assert "groq.com" in config.ACTIVE_BASE_URL
    assert config.CHAT_MODEL == "qwen/qwen3.8-27b"


def test_chat_engine_groq_pipeline():
    kb = KnowledgeBase()
    kb.load_dataset()
    kb.build_tfidf()
    try:
        kb.load_faiss_index()
    except Exception:
        pass

    engine = ChatEngine(kb)

    # 1. Test in-scope query
    stream_gen, sources, rewritten, score = engine.execute_rag_pipeline("Do you provide virtual internships?")
    assert len(sources) > 0
    assert score > 0.20
    
    full_response = "".join(list(stream_gen))
    assert len(full_response) > 10
    # Should contain relevant answer info
    assert "internship" in full_response.lower() or "nullclass" in full_response.lower()

    # 2. Test out-of-scope query triggers fallback
    stream_oos, sources_oos, _, _ = engine.execute_rag_pipeline("Who won the FIFA world cup in 1994?")
    oos_response = "".join(list(stream_oos))
    assert "support" in oos_response.lower() or "nullclass" in oos_response.lower()

