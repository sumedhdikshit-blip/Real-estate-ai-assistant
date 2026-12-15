from rag.assistant import Assistant
from rag.rates import Rates, inr
from tests.conftest import FakeLLM

rates = Rates.load()


def ids(text):
    return [r.locality for r in rates.find(text)]


def test_dataset_is_complete_and_sane():
    assert len(rates.rows) == 135
    assert all(r.low <= r.high for r in rates.rows)


def test_indian_digit_grouping():
    assert inr(120000) == "1,20,000"
    assert inr(5030) == "5,030"
    assert inr(75000) == "75,000"


def test_exact_place_name_is_found():
    assert ids("What is the rate in Worli?") == ["Worli"]
    assert ids("pokhran road price") == ["Pokhran Road 1 & 2"]


def test_specific_name_beats_the_general_one():
    assert ids("andheri west flat price") == ["Andheri West"]


def test_bare_area_name_returns_both_sides():
    assert set(ids("andheri rate")) == {"Andheri West", "Andheri East"}


def test_plain_thane_does_not_pick_one_area():
    assert ids("rate in thane") == []


def test_unrelated_text_matches_nothing():
    assert ids("who won the cricket match") == []


def test_open_ended_range_keeps_the_plus():
    chunk = rates.find("malabar hill")[0].to_chunk()
    assert "1,20,000+" in chunk.text and "unverified" in chunk.text


def test_assistant_puts_the_area_row_first_and_labels_it_unverified(retriever):
    llm = FakeLLM(reply="About 75,000 to 95,400 [1].")
    result = Assistant(retriever, llm, rates=rates).answer("rate in Worli?")
    assert result["mode"] == "llm"
    assert result["sources"][0]["name"].startswith("Indicative Mumbai area rates")
    assert "Worli" in llm.calls[0][0]["content"]


def test_area_question_is_answered_even_if_vectors_find_nothing(retriever):
    result = Assistant(retriever, None, rates=rates).answer("Kharghar")
    assert result["mode"] == "extractive" and "Kharghar" in result["answer"]


def test_off_topic_still_refused_with_rates_loaded(retriever):
    result = Assistant(retriever, FakeLLM(), rates=rates).answer("butter chicken recipe")
    assert result["mode"] == "out_of_scope"
