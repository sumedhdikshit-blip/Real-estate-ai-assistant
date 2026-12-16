import json

from rag import saved
from rag.assistant import Assistant
from tests.conftest import FakeLLM


class CountingLLM(FakeLLM):
    calls = 0

    def complete(self, *a, **k):
        CountingLLM.calls += 1
        return super().complete(*a, **k)


def test_the_committed_saved_answers_match_the_current_code_and_knowledge():
    # If this fails, knowledge/, the rates, the calculator or the prompt changed: run `python -m eval.make_saved`.
    answers = saved.load()
    assert len(answers) >= 10


def test_every_example_chip_has_a_saved_answer():
    from eval.make_saved import example_questions
    answers = saved.load()
    missing = [q for q in example_questions() if saved.normalise(q) not in answers]
    assert missing == []


def test_stale_answers_are_ignored(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"fingerprint": "not-the-current-one", "answers": {"x": {"answer": "old"}}}), encoding="utf-8")
    assert saved.load(path) == {}
    assert saved.load(tmp_path / "missing.json") == {}


def test_a_saved_answer_is_served_without_calling_the_model(make_assistant):
    CountingLLM.calls = 0
    a = make_assistant(CountingLLM())
    canned = {"answer": "saved text", "sources": [], "mode": "llm", "model_used": "m", "disclaimer": "d",
              "query_used": "q", "top_similarity": 1.0}
    a.saved = {saved.normalise("What is RERA?"): canned}
    out = a.answer("  what   is rera? ")
    assert out["answer"] == "saved text" and CountingLLM.calls == 0
    assert a.answer("what is rera?", history=[{"role": "user", "content": "hi"}])["answer"] != "saved text"  # follow-ups run normally
