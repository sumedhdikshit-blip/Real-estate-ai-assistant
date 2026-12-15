"""Hybrid retrieval: vector search (meaning) + BM25 (exact words), merged with
Reciprocal Rank Fusion.

Why hybrid: vectors find text with the same meaning but can miss exact terms such as
"OC" or "FSI". BM25 finds exact terms but misses paraphrases. Fusing both ranks is
more reliable than either one alone (see eval/run_eval.py for the numbers).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, tokenize
from .embeddings import Embedder
from .store import VectorStore

RRF_K = 60  # standard constant from the original Reciprocal Rank Fusion paper
POOL = 10   # candidates taken from each search before merging


@dataclass
class Hit:
    chunk: Chunk
    vector_score: float  # cosine similarity, -1 to 1
    bm25_score: float
    fused_score: float


@dataclass
class Retrieval:
    hits: list[Hit]
    in_scope: bool
    top_similarity: float
    top_keyword: float = 0.0


class Retriever:
    # "In scope" rule: the meaning must match strongly, or match moderately while at least
    # some real keywords also match. These numbers were tuned on the small set in eval/.
    STRONG_SIMILARITY = 0.32
    MIN_KEYWORD_SCORE = 2.0

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder,
                 min_similarity: float = 0.25):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.store = VectorStore(vectors)
        self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks])
        self.min_similarity = min_similarity

    def retrieve(self, query: str, k: int = 4, mode: str = "hybrid") -> Retrieval:
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"unknown mode: {mode}")
        qvec = self.embedder.embed_query(query)

        vector_rank = [pos for pos, _ in self.store.search(qvec, POOL)]
        bm25_all = self.bm25.get_scores(tokenize(query))
        bm25_rank = [int(p) for p in np.argsort(-bm25_all)[:POOL] if bm25_all[p] > 0]

        fused: dict[int, float] = {}
        if mode in ("hybrid", "vector"):
            for rank, pos in enumerate(vector_rank):
                fused[pos] = fused.get(pos, 0.0) + 1.0 / (RRF_K + rank + 1)
        if mode in ("hybrid", "bm25"):
            for rank, pos in enumerate(bm25_rank):
                fused[pos] = fused.get(pos, 0.0) + 1.0 / (RRF_K + rank + 1)

        ordered = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = [Hit(chunk=self.chunks[p],
                    vector_score=float(self.vectors[p] @ qvec),
                    bm25_score=float(bm25_all[p]),
                    fused_score=fused[p]) for p in ordered]

        top_sim = float(max((self.vectors @ qvec), default=-1.0)) if len(self.vectors) else -1.0
        top_kw = float(bm25_all.max()) if len(bm25_all) else 0.0
        in_scope = top_sim >= self.STRONG_SIMILARITY or (
            top_sim >= self.min_similarity and top_kw >= self.MIN_KEYWORD_SCORE)
        return Retrieval(hits=hits, in_scope=in_scope, top_similarity=top_sim, top_keyword=top_kw)
