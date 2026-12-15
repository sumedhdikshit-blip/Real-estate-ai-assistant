"""The full question-to-answer flow."""
from __future__ import annotations

import re

from .llm import LLM, LLMError, REWRITE_PROMPT, build_messages
from .costs import calc_chunk
from .rates import Rates
from .retriever import Hit, Retriever

OUT_OF_SCOPE = (
    "I couldn't find this in my knowledge base, so I won't guess. I can help with Indian real "
    "estate topics such as RERA, carpet vs built-up area, stamp duty and registration, home "
    "loans, property documents and buying checklists."
)
DISCLAIMER = "General information only, not legal or financial advice. Confirm current rules with the official authority."


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM | None = None, top_k: int = 4, rates: Rates | None = None):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.rates = rates

    # -- steps ---------------------------------------------------------------
    def _standalone_query(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up like 'and for resale?' into a full search query."""
        if not history or self.llm is None:
            return question
        recent = history[-4:]
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
        try:
            query = self.llm.complete(
                [{"role": "system", "content": REWRITE_PROMPT},
                 {"role": "user", "content": f"History:\n{transcript}\n\nLast message: {question}"}],
                max_tokens=400, temperature=0.0).strip()
            return query if 0 < len(query) <= 300 else question
        except LLMError:
            return question

    @staticmethod
    def _source_dicts(hits: list[Hit], cited: set[int]) -> list[dict]:
        out = []
        for i, h in enumerate(hits, start=1):
            out.append({
                "name": f"{h.chunk.title} - {h.chunk.section}",
                "url": h.chunk.url,
                "description": h.chunk.description,
                "snippet": h.chunk.text[:220] + ("..." if len(h.chunk.text) > 220 else ""),
                "score": round(h.vector_score, 3),
                "cited": i in cited,
            })
        return out

    @staticmethod
    def _extractive_answer(hits: list[Hit]) -> str:
        lines = ["The language model is not available right now, so here are the most relevant passages:"]
        for i, h in enumerate(hits, start=1):
            lines.append(f"\n**[{i}] {h.chunk.title} - {h.chunk.section}**\n{h.chunk.text}")
        return "\n".join(lines)

    # -- public --------------------------------------------------------------
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []
        query = self._standalone_query(question, history)
        result = self.retriever.retrieve(query, k=self.top_k)

        # Exact place-name matches (e.g. "Worli") come first, then the closest passages.
        rate_chunks = self.rates.chunks_for(question, query) if self.rates else []
        calc = calc_chunk(question, query, rates=self.rates)  # question first, so its own amount wins
        rate_chunks = ([calc] if calc else []) + rate_chunks
        if rate_chunks:
            rate_hits = [Hit(chunk=c, vector_score=1.0, bm25_score=0.0, fused_score=1.0) for c in rate_chunks]
            related = [h for h in result.hits if h.vector_score >= 0.35][:2] if result.in_scope else []
            result.hits = rate_hits + related
            result.in_scope = True

        base = {"query_used": query, "disclaimer": DISCLAIMER,
                "top_similarity": round(result.top_similarity, 3)}

        if not result.in_scope or not result.hits:
            return {**base, "answer": OUT_OF_SCOPE, "sources": [], "mode": "out_of_scope", "model_used": "none"}

        if self.llm is None:
            return {**base, "answer": self._extractive_answer(result.hits),
                    "sources": self._source_dicts(result.hits, set()), "mode": "extractive", "model_used": "none"}

        try:
            text = self.llm.complete(build_messages(question, result.hits, history))
        except LLMError:
            return {**base, "answer": self._extractive_answer(result.hits),
                    "sources": self._source_dicts(result.hits, set()), "mode": "extractive", "model_used": "none"}

        if text.strip().lower().startswith("i don't have that information"):
            # The model looked at the passages and found nothing relevant: do not show them as sources.
            return {**base, "answer": text, "sources": [], "mode": "llm", "model_used": self.llm.name}

        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(result.hits)}
        return {**base, "answer": text, "sources": self._source_dicts(result.hits, cited),
                "mode": "llm", "model_used": self.llm.name}
