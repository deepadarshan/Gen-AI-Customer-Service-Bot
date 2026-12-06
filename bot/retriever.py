import re
from typing import List, Dict, Any, Tuple
from bot import config
from bot.knowledge_base import KnowledgeBase


def _normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for exact/near-exact FAQ matching."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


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

        norm_query = _normalize_text(query)
        q_tokens = set(norm_query.split())

        for match in matches:
            norm_prompt = _normalize_text(match["prompt"])
            if norm_query and norm_query == norm_prompt:
                match["score"] = 1.0
            elif q_tokens and norm_prompt:
                p_tokens = set(norm_prompt.split())
                overlap = len(q_tokens & p_tokens) / max(len(q_tokens | p_tokens), 1)
                if overlap >= 0.80:
                    match["score"] = max(match["score"], 0.92)

        matches.sort(key=lambda x: x["score"], reverse=True)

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
