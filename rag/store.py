"""Vector store: FAISS when it can be loaded, plain NumPy otherwise.

Both do an exact cosine search (inner product on unit vectors). For a few thousand
chunks exact search is instant, and it avoids approximate-search mistakes.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk

try:
    import faiss  # type: ignore
except Exception:  # not installed, or blocked by the operating system
    faiss = None


class VectorStore:
    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.dim = self.vectors.shape[1] if len(self.vectors) else 0
        self.backend = "faiss" if faiss is not None else "numpy"
        self._index = None
        if faiss is not None and len(self.vectors):
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(self.vectors)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return [(chunk position, cosine similarity)] for the k closest chunks."""
        if not len(self.vectors):
            return []
        k = min(k, len(self.vectors))
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        if self._index is not None:
            scores, ids = self._index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        scores = self.vectors @ q[0]
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


def save(folder: Path, chunks: list[Chunk], vectors: np.ndarray, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", vectors)
    (folder / "chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(folder: Path) -> tuple[list[Chunk], np.ndarray, dict]:
    chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
    vectors = np.load(folder / "vectors.npy")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return chunks, vectors, meta
