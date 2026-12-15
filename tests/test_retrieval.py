import numpy as np
import pytest

from rag.store import VectorStore


def test_numpy_and_faiss_give_the_same_answer():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(30, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = vectors[7] + 0.01
    query /= np.linalg.norm(query)

    store = VectorStore(vectors)
    top = store.search(query, 3)
    assert top[0][0] == 7                      # the vector itself is the closest
    expected = np.argsort(-(vectors @ query))[:3]
    assert [i for i, _ in top] == list(expected)


def test_search_on_empty_store():
    assert VectorStore(np.zeros((0, 4), dtype=np.float32)).search(np.ones(4), 3) == []


def test_retriever_finds_the_right_chunk(retriever):
    result = retriever.retrieve("separate escrow account for buyer money", k=2)
    assert result.in_scope
    assert result.hits[0].chunk.section == "Escrow"


def test_hybrid_is_sorted_by_fused_score(retriever):
    hits = retriever.retrieve("complain about delayed possession", k=3).hits
    scores = [h.fused_score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_off_topic_question_is_out_of_scope(retriever):
    assert not retriever.retrieve("butter chicken recipe", k=2).in_scope


def test_unknown_mode_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("anything", mode="magic")
