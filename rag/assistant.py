"""The full question-to-answer flow."""
from __future__ import annotations

import re
import time
from collections import OrderedDict

from .llm import LLM, LLMError, REWRITE_PROMPT, build_messages
from .costs import calc_chunk
from .money_guard import safe_answer, unsupported
from .rates import Rates
from .retriever import Hit, Retriever

PLOT_REPLY = ("I don't have prices for plots or land, only for flats, so I won't estimate one. For a plot, check recent "
              "registered sales on the IGR Index II records and the ready reckoner rate for that village. I can help with "
              "a flat in a named area, for example \"1000 sq ft flat in Karjat\".")

OUT_OF_SCOPE = (
    "I couldn't find this in my knowledge base, so I won't guess. I can help with Indian real "
    "estate topics such as RERA, carpet vs built-up area, stamp duty and registration, home "
    "loans, property documents and buying checklists."
)
CACHE_SECONDS = 3600
CACHE_SIZE = 200


def tidy(text: str) -> str:
    """Models sometimes write citations as 【1】 or 【1†L1-L3】 and use curly apostrophes; make both plain."""
    return re.sub(r"【(\d+)(?:†[^】]*)?】", r"[\1]", text).replace("\u2019", "'")


GREETING = re.compile(r"^(?:hi+|hello+|hey+|hii+|hola|yo|namaste|good\s+(?:morning|afternoon|evening))(?:\s+(?:there|bot|propai|assistant))?$")
THANKS = re.compile(r"^(?:thanks|thank\s+you|thx|ty|great|awesome|nice|cool|ok|okay|got\s+it)(?:\s+(?:a\s+lot|so\s+much|bro|man|buddy))?$")
HELP = re.compile(r"\b(?:what\s+can\s+you\s+do|what\s+do\s+you\s+do|who\s+are\s+you|what\s+are\s+you|what\s+is\s+propai"
                  r"|how\s+(?:do|does)\s+(?:this|it)\s+work|what\s+can\s+i\s+ask|what\s+should\s+i\s+ask)\b|^help(?:\s+me)?$")
INTRO = ("Hi! I'm PropAI, an assistant for buying a flat in Mumbai and the wider MMR.\n\n"
         "I can work out the all-in cost of a flat (stamp duty, registration, GST, brokerage, EMI), check whether a broker's quote "
         "is fair, compare areas, and explain RERA, documents, home loans and what to do if a builder is late. "
         "Every answer shows its sources, and I'll say so when I don't know.\n\n"
         "Try: \"What will a 2 Cr flat cost me in Thane?\" or \"Matunga vs Thane\".")
THANKS_REPLY = "You're welcome! Ask me anything else about buying a flat, or try a cost check like \"EMI on a 50 lakh loan at 9% for 15 years\"."


def small_talk(question: str) -> str | None:
    """A greeting, a thank-you or 'what can you do?' gets a friendly fixed reply, not 'not in my knowledge base'."""
    q = re.sub(r"[^a-z\s]", " ", question.lower())
    q = " ".join(q.split())
    if not q or len(q.split()) > 8:
        return None
    if GREETING.match(q) or HELP.search(q):
        return INTRO
    if THANKS.match(q):
        return THANKS_REPLY
    return None


DISCLAIMER = "General information only, not legal or financial advice. Confirm current rules with the official authority."


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM | None = None, top_k: int = 4, rates: Rates | None = None):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.rates = rates
        self._cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.saved: dict[str, dict] = {}   # pre-written answers to the example questions (see rag/saved.py)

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
        lines = ["The AI model is busy or off right now, so here are the most relevant passages from the knowledge base:"]
        for i, h in enumerate(hits, start=1):
            lines.append(f"\n**[{i}] {h.chunk.title} - {h.chunk.section}**\n{h.chunk.text}")
        return "\n".join(lines)

    # -- public --------------------------------------------------------------
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        """Same question, no chat history: answered from a one-hour cache (saves the free-tier quota)."""
        key = " ".join(question.lower().split())
        if not history and key in self._cache and time.time() - self._cache[key][0] < CACHE_SECONDS:
            return dict(self._cache[key][1])
        talk = small_talk(question)
        if talk:
            return {"query_used": question, "disclaimer": DISCLAIMER, "top_similarity": 0.0, "answer": talk,
                    "sources": [], "mode": "small_talk", "model_used": "none"}
        if not history and key in self.saved:
            return dict(self.saved[key])
        result = self._answer(question, history)
        if not history and result["mode"] == "llm":
            self._cache[key] = (time.time(), result)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        return result

    def _answer(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []
        query = self._standalone_query(question, history)
        result = self.retriever.retrieve(query, k=self.top_k)

        # Exact place-name matches (e.g. "Worli") come first, then the closest passages.
        rate_chunks = self.rates.chunks_for(question, query) if self.rates else []
        calc = calc_chunk(question, query, rates=self.rates)  # question first, so its own amount wins
        rate_chunks = ([calc] if calc else []) + rate_chunks
        if rate_chunks:
            rate_hits = [Hit(chunk=c, vector_score=1.0, bm25_score=0.0, fused_score=1.0) for c in rate_chunks]
            related = [h for h in result.hits if h.vector_score >= 0.30][:3] if result.in_scope else []
            result.hits = rate_hits + related
            result.in_scope = True

        base = {"query_used": query, "disclaimer": DISCLAIMER,
                "top_similarity": round(result.top_similarity, 3)}

        if calc and calc.section == "Price for this area" and "do not apply to plots" in calc.text:
            # Only flat rates exist. The model would present them as plot rates, so it is not asked.
            return {**base, "answer": PLOT_REPLY, "sources": [], "mode": "out_of_scope", "model_used": "none"}

        if not result.in_scope or not result.hits:
            return {**base, "answer": OUT_OF_SCOPE, "sources": [], "mode": "out_of_scope", "model_used": "none"}

        if self.llm is None:
            return {**base, "answer": self._extractive_answer(result.hits),
                    "sources": self._source_dicts(result.hits, set()), "mode": "extractive", "model_used": "none"}

        try:
            messages = build_messages(question, result.hits, history)
            text = tidy(self.llm.complete(messages))
            # every rupee figure must be traceable to what the model was given
            given = " ".join(m["content"] for m in messages if m["role"] != "assistant")
            if unsupported(text, given):
                again = messages + [{"role": "assistant", "content": text}, {"role": "user", "content":
                        "Some money figures in your answer are not in the passages. Answer again, copying figures "
                        "exactly as written there. Do no arithmetic and no unit conversion."}]
                text = tidy(self.llm.complete(again))
                if unsupported(text, given):
                    text = safe_answer(calc.text if calc else None)
        except LLMError:
            return {**base, "answer": self._extractive_answer(result.hits),
                    "sources": self._source_dicts(result.hits, set()), "mode": "extractive", "model_used": "none"}

        if text.strip().lower().startswith("i don't have that information"):
            # The model looked at the passages and found nothing relevant: do not show them as sources.
            return {**base, "answer": text, "sources": [], "mode": "llm", "model_used": self.llm.name}

        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(result.hits)}
        return {**base, "answer": text, "sources": self._source_dicts(result.hits, cited),
                "mode": "llm", "model_used": self.llm.name}
