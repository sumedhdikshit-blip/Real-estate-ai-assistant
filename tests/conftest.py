"""Shared test helpers. The tests need no internet, no model download and no API key."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.assistant import Assistant  # noqa: E402
from rag.chunking import chunk_document, tokenize  # noqa: E402
from rag.retriever import Retriever  # noqa: E402

DOCS = {
    "rera": "---\ntitle: RERA\ndescription: buyer protection law\n---\n# RERA\n\n"
            "## Escrow\nThe promoter must keep seventy percent of buyer money in a separate escrow bank account.\n\n"
            "## Complaints\nA buyer can complain to the state RERA authority about delayed possession.\n",
    "stamp": "---\ntitle: Stamp duty\ndescription: tax on property transfer\n---\n# Stamp duty\n\n"
             "## Rate\nStamp duty is a state tax charged on the property value at registration.\n",
}


class FakeEmbedder:
    """Hashes words into a 64-number vector. Texts that share words end up close together."""
    name = "fake-hash-embedder"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for w in tokenize(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts, batch_size=32):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, q):
        return self._vec(q)


class FakeLLM:
    name = "fake-llm"

    def __init__(self, reply="Escrow keeps buyer money safe [1].", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def complete(self, messages, max_tokens=600, temperature=0.2):
        from rag.llm import LLMError
        self.calls.append(messages)
        if self.fail:
            raise LLMError("boom")
        return self.reply


@pytest.fixture
def chunks():
    out = []
    for doc_id, raw in DOCS.items():
        out += chunk_document(doc_id, raw, f"{doc_id}.md")
    return out


@pytest.fixture
def retriever(chunks):
    emb = FakeEmbedder()
    vectors = emb.embed([c.embed_text for c in chunks])
    return Retriever(chunks, vectors, emb, min_similarity=0.2)


@pytest.fixture
def make_assistant(retriever):
    def _make(llm=None):
        return Assistant(retriever, llm)
    return _make
