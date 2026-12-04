import time
from typing import List, Dict, Any, Generator, Optional, Tuple
from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from bot import config
from bot.knowledge_base import KnowledgeBase
from bot.retriever import Retriever
from bot.logger import ChatLogger
from bot.prompts import (
    SYSTEM_PROMPT,
    REWRITE_PROMPT_SYSTEM,
    RAG_USER_TEMPLATE,
    FALLBACK_MESSAGE
)


class ChatEngine:
    """End-to-end conversation coordinator: memory, rewriting, RAG, streaming, fallback."""

    def __init__(self, knowledge_base: KnowledgeBase, logger: Optional[ChatLogger] = None):
        self.kb = knowledge_base
        self.retriever = Retriever(knowledge_base)
        self.logger = logger or ChatLogger()
        self.memory: List[Dict[str, str]] = []  # list of {"role": "user"|"assistant", "content": str}

    def reset_memory(self) -> None:
        """Clear conversation history."""
        self.memory.clear()

    def add_to_memory(self, role: str, content: str) -> None:
        """Add turn and prune to config.MAX_HISTORY_TURNS * 2 messages."""
        self.memory.append({"role": role, "content": content})
        max_messages = config.MAX_HISTORY_TURNS * 2
        if len(self.memory) > max_messages:
            self.memory = self.memory[-max_messages:]

    def _get_openai_client(self) -> Optional[OpenAI]:
        """Lazy load OpenAI / Groq client."""
        if not config.IS_ONLINE or not config.ACTIVE_API_KEY:
            return None
        if config.ACTIVE_BASE_URL:
            return OpenAI(api_key=config.ACTIVE_API_KEY, base_url=config.ACTIVE_BASE_URL)
        return OpenAI(api_key=config.ACTIVE_API_KEY)

    def rewrite_query_with_history(self, current_query: str) -> str:
        """
        If prior history exists, rewrite follow-up questions ('what about EMI for that?')
        into a standalone self-contained query.
        """
        # If no history or offline, return raw query
        if not self.memory or not config.IS_ONLINE:
            return current_query

        client = self._get_openai_client()
        if not client:
            return current_query

        history_summary = []
        for msg in self.memory[-4:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_summary.append(f"{role}: {msg['content']}")
        history_text = "\n".join(history_summary)

        user_content = f"Chat History:\n{history_text}\n\nLatest User Message: {current_query}"

        for attempt in range(config.API_MAX_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=config.CHAT_MODEL,
                    messages=[
                        {"role": "system", "content": REWRITE_PROMPT_SYSTEM},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.0,
                    max_tokens=100
                )
                rewritten = response.choices[0].message.content.strip()
                if rewritten:
                    return rewritten
                return current_query
            except (RateLimitError, APIConnectionError):
                if attempt < config.API_MAX_RETRIES - 1:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                return current_query
            except Exception:
                return current_query
        return current_query

    def execute_rag_pipeline(
        self,
        user_message: str,
        threshold: float = config.SIMILARITY_THRESHOLD,
        top_k: int = config.TOP_K
    ) -> Tuple[Generator[str, None, None], List[Dict[str, Any]], str, float]:
        """
        Executes query validation -> rewrite -> retrieval -> threshold check -> streaming answer.
        Returns:
            (stream_generator, sources, rewritten_query, top_score)
        """
        # Trim and limit input length
        cleaned_input = user_message.strip()[:config.MAX_INPUT_CHARS]

        # Guard against empty query
        if not cleaned_input:
            def empty_stream():
                yield "Please provide a valid question."
            return empty_stream(), [], "", 0.0

        # 1. Rewrite query if follow-up
        rewritten_query = self.rewrite_query_with_history(cleaned_input)

        # 2. Retrieve top matches
        matches, is_confident = self.retriever.retrieve(
            query=rewritten_query,
            top_k=top_k,
            threshold=threshold
        )

        top_score = matches[0]["score"] if matches else 0.0

        # 3. Fallback check: low confidence or out-of-scope
        if not is_confident or not matches:
            def fallback_stream():
                yield FALLBACK_MESSAGE
            # Log turn
            self.logger.log_interaction(
                question=cleaned_input,
                rewritten_query=rewritten_query,
                top_score=top_score,
                answer=FALLBACK_MESSAGE,
                sources="None (Below threshold)",
                mode=f"Online ({config.LLM_PROVIDER.title()})" if config.IS_ONLINE else "Offline"
            )
            self.add_to_memory("user", cleaned_input)
            self.add_to_memory("assistant", FALLBACK_MESSAGE)
            return fallback_stream(), matches, rewritten_query, top_score

        # 4. Offline mode: return best matching official answer directly
        if not config.IS_ONLINE:
            best_answer = matches[0]["response"]

            def offline_stream():
                for word in best_answer.split(" "):
                    yield word + " "
                    time.sleep(0.015)

            sources_summary = f"{matches[0]['prompt']} (score: {matches[0]['score']:.2f})"
            self.logger.log_interaction(
                question=cleaned_input,
                rewritten_query=rewritten_query,
                top_score=top_score,
                answer=best_answer,
                sources=sources_summary,
                mode="Offline"
            )
            self.add_to_memory("user", cleaned_input)
            self.add_to_memory("assistant", best_answer)
            return offline_stream(), matches, rewritten_query, top_score

        # 5. Online mode: stream OpenAI response
        context_str = self.retriever.format_context(matches)
        user_prompt = RAG_USER_TEMPLATE.format(context=context_str, question=rewritten_query)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in self.memory[-4:]:
            messages.append(turn)
        messages.append({"role": "user", "content": user_prompt})

        client = self._get_openai_client()

        def online_stream():
            collected_response = []
            try:
                response = client.chat.completions.create(
                    model=config.CHAT_MODEL,
                    messages=messages,
                    temperature=0.2,
                    stream=True
                )
                for chunk in response:
                    delta = chunk.choices[0].delta.content or ""
                    collected_response.append(delta)
                    yield delta

                full_answer = "".join(collected_response)
                sources_summary = ", ".join(
                    [f"{m['prompt'][:40]}... ({m['score']:.2f})" for m in matches[:2]]
                )
                self.logger.log_interaction(
                    question=cleaned_input,
                    rewritten_query=rewritten_query,
                    top_score=top_score,
                    answer=full_answer,
                    sources=sources_summary,
                    mode=f"Online ({config.LLM_PROVIDER.title()})" if config.IS_ONLINE else "Offline"
                )
                self.add_to_memory("user", cleaned_input)
                self.add_to_memory("assistant", full_answer)

            except (RateLimitError, APIConnectionError, APIError) as e:
                err_msg = f"API error occurred: {str(e)[:100]}. Falling back to verified official FAQ answer.\n\n"
                yield err_msg
                best_answer = matches[0]["response"]
                yield best_answer
                self.add_to_memory("user", cleaned_input)
                self.add_to_memory("assistant", best_answer)

            except Exception as e:
                yield f"An unexpected error occurred: {str(e)[:100]}. Please contact support."

        return online_stream(), matches, rewritten_query, top_score
