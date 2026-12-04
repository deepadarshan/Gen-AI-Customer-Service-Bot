from typing import List, Dict, Any, Tuple
from bot import config
from bot.knowledge_base import KnowledgeBase


class Retriever:
    """Retrieves the top-k relevant FAQ matches applying similarity thresholding."""

    def __init__(self, knowledge_base: KnowledgeBase):
        self.kb = knowledge_base

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIMILARITY_THRESHOLD
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Search for top-k matches.
        Returns:
            (results, is_confident): results list and boolean flag indicating
            if the top match satisfies the similarity threshold.
        """
        query = query.strip()
        if not query:
            return [], False

        # Attempt FAISS first, automatically falls back to TF-IDF
        if self.kb.faiss_loaded:
            matches = self.kb.search_faiss(query, top_k=top_k)
        else:
            matches = self.kb.search_tfidf(query, top_k=top_k)

        if not matches:
            return [], False

        best_score = matches[0]["score"]
        is_confident = best_score >= threshold

        return matches, is_confident

    @staticmethod
    def format_context(matches: List[Dict[str, Any]]) -> str:
        """Format retrieved FAQ documents for prompt injection."""
        context_blocks = []
        for i, match in enumerate(matches, 1):
            context_blocks.append(
                f"[FAQ {i}] (Score: {match['score']:.2f}, Source: {match['source']})\n"
                f"Question: {match['prompt']}\n"
                f"Official Answer: {match['response']}"
            )
        return "\n\n".join(context_blocks)
