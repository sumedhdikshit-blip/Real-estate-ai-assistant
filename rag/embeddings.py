"""Sentence embeddings from a HuggingFace model, run with ONNX Runtime.

Why ONNX Runtime and not sentence-transformers: the model is the same HuggingFace
model (for example all-MiniLM-L6-v2 or bge-small), but the install is small (no PyTorch),
so the app is light enough to deploy on a free server.
"""
from __future__ import annotations

import numpy as np

import os

# name -> (HuggingFace repo, pooling, prefix added only to questions)
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "bge-small": ("BAAI/bge-small-en-v1.5", "cls",
                  "Represent this sentence for searching relevant passages: "),
}
DEFAULT_MODEL = os.getenv("EMBED_MODEL", "minilm")
MAX_TOKENS = 256


class Embedder:
    """Turns text into unit-length vectors, so a dot product equals cosine similarity."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.repo, self.pooling, self.query_prefix = MODELS[model]
        self._session = None
        self._tokenizer = None

    @property
    def name(self) -> str:
        return self.repo

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(self.repo, "onnx/model.onnx")
        tokenizer_path = hf_hub_download(self.repo, "tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}

    def embed_query(self, question: str) -> np.ndarray:
        """Embed a user question (some models expect a special prefix for questions)."""
        return self.embed([self.query_prefix + question])[0]

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self._load()
        batches = []
        for start in range(0, len(texts), batch_size):
            batches.append(self._embed_batch(texts[start:start + batch_size]))
        return np.vstack(batches) if batches else np.zeros((0, 384), dtype=np.float32)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        token_vectors = self._session.run(None, feed)[0]
        if self.pooling == "cls":      # first token summarises the sentence
            pooled = token_vectors[:, 0, :]
        else:                          # mean over the real tokens only
            m = mask[..., None].astype(np.float32)
            pooled = (token_vectors * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-9, None)).astype(np.float32)
