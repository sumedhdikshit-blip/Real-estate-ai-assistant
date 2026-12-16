"""PropAI - FastAPI backend.

Run:   uvicorn api:app --reload        then open http://127.0.0.1:8000
"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag import ingest, saved, store
from rag.assistant import Assistant
from rag.embeddings import Embedder
from rag.llm import make_llm
from rag.rates import DESCRIPTION as RATES_DESC, DOC_ID as RATES_ID, TITLE as RATES_TITLE, Rates, DATA as RATES_FILE
from rag.retriever import Retriever

load_dotenv()
log = logging.getLogger("propai")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ROOT = Path(__file__).resolve().parent
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.25"))
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))


# ---- request / response models --------------------------------------------
class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str

    @field_validator("content")
    @classmethod
    def shorten(cls, v: str) -> str:
        """Old answers can be long; keep only the start instead of rejecting the whole request."""
        return v[:1500]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    chat_history: list[Message] = Field(default_factory=list, max_length=20)


class Source(BaseModel):
    name: str
    url: str = ""
    description: str = ""
    snippet: str = ""
    score: float = 0.0
    cited: bool = False


class ChatResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    answer: str
    sources: list[Source]
    model_used: str
    mode: str  # llm | extractive | out_of_scope | small_talk
    query_used: str
    top_similarity: float
    disclaimer: str


# ---- tiny in-memory rate limiter (per client IP) ----------------------------
_hits: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    now = time.time()
    window = _hits[request.client.host if request.client else "unknown"]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
    window.append(now)
    if len(_hits) > 2000:  # forget visitors who have been quiet for a minute, so memory cannot grow without limit
        for ip in [ip for ip, w in _hits.items() if not w or now - w[-1] > 60]:
            del _hits[ip]


# ---- start-up: load (or build) the index -----------------------------------
def build_assistant() -> Assistant:
    embedder = Embedder()
    if not ingest.index_is_fresh(model_name=embedder.name):
        log.info("Index missing or out of date, building it from knowledge/ ...")
        ingest.build_index(embedder)
    chunks, vectors, meta = store.load(ingest.INDEX_DIR)
    retriever = Retriever(chunks, vectors, embedder, min_similarity=MIN_SIMILARITY)
    llm = make_llm()
    log.info("Ready: %d chunks, vector backend=%s, model=%s",
             len(chunks), retriever.store.backend, llm.name if llm else "none (extractive mode)")
    rates = Rates.load() if RATES_FILE.exists() else None
    assistant = Assistant(retriever, llm, rates=rates)
    assistant.saved = saved.load()
    log.info("Saved example answers: %d", len(assistant.saved))
    return assistant


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "assistant"):  # tests set a fake one before start-up
        app.state.assistant = build_assistant()
    yield


app = FastAPI(title="PropAI - Real Estate Assistant",
              description="Answers Indian real estate questions from a knowledge base, with citations.",
              version="2.0.0", lifespan=lifespan)

allowed = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=allowed, allow_methods=["GET", "POST"], allow_headers=["*"])


def get_assistant(request: Request) -> Assistant:
    return request.app.state.assistant


# ---- endpoints ----------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/status")
async def status(assistant: Assistant = Depends(get_assistant)):
    """Used by the web page: shows what the assistant knows about."""
    docs: dict[str, dict] = {}
    for c in assistant.retriever.chunks:
        docs.setdefault(c.doc_id, {"name": c.title, "url": c.url, "description": c.description})
    if assistant.rates:
        docs[RATES_ID] = {"name": RATES_TITLE, "url": "", "description": RATES_DESC}
    return {
        "status": "online",
        "model": assistant.llm.name if assistant.llm else "none (extractive mode)",
        "vector_backend": assistant.retriever.store.backend,
        "embedding_model": assistant.retriever.embedder.name,
        "chunks": len(assistant.retriever.chunks),
        "knowledge_sources": len(docs),
        "sources": list(docs.values()),
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
async def chat(request: ChatRequest, assistant: Assistant = Depends(get_assistant)):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    history = [m.model_dump() for m in request.chat_history]
    result = assistant.answer(question, history)
    log.info("mode=%s sim=%.2f q=%r", result["mode"], result["top_similarity"], question[:80])
    return result


@app.post("/search", dependencies=[Depends(rate_limit)])
async def search(request: ChatRequest, assistant: Assistant = Depends(get_assistant)):
    """Retrieval only, with scores. Useful to see why an answer was given."""
    res = assistant.retriever.retrieve(request.question.strip(), k=assistant.top_k)
    return {
        "in_scope": res.in_scope,
        "top_similarity": round(res.top_similarity, 3),
        "hits": [{"id": h.chunk.id, "title": h.chunk.title, "section": h.chunk.section,
                  "cosine": round(h.vector_score, 3), "bm25": round(h.bm25_score, 2),
                  "text": h.chunk.text} for h in res.hits],
    }


# The web page is served from the same address, so no CORS problems and no second server.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
