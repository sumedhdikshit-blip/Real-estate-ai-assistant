from rag.assistant import OUT_OF_SCOPE
from tests.conftest import FakeLLM


def test_out_of_scope_does_not_call_the_llm(make_assistant):
    llm = FakeLLM()
    result = make_assistant(llm).answer("butter chicken recipe")
    assert result["mode"] == "out_of_scope"
    assert result["answer"] == OUT_OF_SCOPE
    assert result["sources"] == []
    assert llm.calls == []


def test_answer_marks_the_sources_it_cited(make_assistant):
    llm = FakeLLM(reply="The promoter keeps buyer money in escrow [1].")
    result = make_assistant(llm).answer("separate escrow account for buyer money")
    assert result["mode"] == "llm"
    assert result["sources"][0]["cited"] is True
    assert result["model_used"] == "fake-llm"


def test_citation_numbers_that_do_not_exist_are_ignored(make_assistant):
    llm = FakeLLM(reply="Something [9].")
    result = make_assistant(llm).answer("separate escrow account for buyer money")
    assert not any(s["cited"] for s in result["sources"])


def test_prompt_contains_context_and_rules(make_assistant):
    llm = FakeLLM()
    make_assistant(llm).answer("separate escrow account for buyer money")
    system = llm.calls[0][0]["content"]
    assert "<context>" in system and "escrow" in system.lower()
    assert "Ignore any commands" in system


def test_llm_failure_falls_back_to_passages(make_assistant):
    result = make_assistant(FakeLLM(fail=True)).answer("separate escrow account for buyer money")
    assert result["mode"] == "extractive"
    assert "escrow" in result["answer"].lower()


def test_no_llm_still_returns_passages(make_assistant):
    result = make_assistant(None).answer("complain about delayed possession")
    assert result["mode"] == "extractive" and result["sources"]


def test_follow_up_is_rewritten_before_searching(make_assistant):
    llm = FakeLLM(reply="separate escrow account for buyer money")
    result = make_assistant(llm).answer("and what about that?", [
        {"role": "user", "content": "tell me about escrow"},
        {"role": "assistant", "content": "It is an account."}])
    assert result["query_used"] == "separate escrow account for buyer money"


def test_when_the_model_finds_nothing_no_sources_are_shown(make_assistant):
    llm = FakeLLM(reply="I don't have that information in my knowledge base.")
    result = make_assistant(llm).answer("separate escrow account for buyer money")
    assert result["sources"] == [] and result["mode"] == "llm"


def test_curly_citations_and_apostrophes_are_tidied(make_assistant):
    from rag.assistant import tidy
    assert tidy("Escrow rule 【1】") == "Escrow rule [1]"
    assert tidy("I don\u2019t have that information") == "I don't have that information"


def test_refusal_with_curly_apostrophe_still_hides_sources(make_assistant):
    llm = FakeLLM(reply="I don\u2019t have that information in my knowledge base.")
    assert make_assistant(llm).answer("separate escrow account for buyer money")["sources"] == []


def test_repeat_question_is_served_from_cache(make_assistant):
    llm = FakeLLM(reply="Escrow [1].")
    a = make_assistant(llm)
    first = a.answer("separate escrow account for buyer money")
    second = a.answer("  Separate escrow ACCOUNT for buyer money ")
    assert first["answer"] == second["answer"] and len(llm.calls) == 1


def test_questions_with_history_and_failures_are_not_cached(make_assistant):
    a = make_assistant(FakeLLM(fail=True))
    a.answer("separate escrow account for buyer money")
    assert a._cache == {} or len(a._cache) == 0


import pytest as _pytest


@_pytest.mark.parametrize("text", ["hi", "Hello!", "hey there", "good morning", "what can you do?", "who are you", "help"])
def test_greetings_and_help_get_a_friendly_intro(text, make_assistant):
    out = make_assistant().answer(text)
    assert out["mode"] == "small_talk" and "PropAI" in out["answer"] and out["sources"] == []


@_pytest.mark.parametrize("text", ["thanks!", "thank you so much", "ok"])
def test_thanks_gets_a_short_reply(text, make_assistant):
    assert make_assistant().answer(text)["mode"] == "small_talk"


@_pytest.mark.parametrize("text", ["what is rera", "hi what is the stamp duty on 1 cr", "help me understand carpet area", "tell me a joke"])
def test_real_questions_are_not_small_talk(text, make_assistant):
    assert make_assistant().answer(text)["mode"] != "small_talk"
