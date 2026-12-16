import pytest
from rag.assistant import Assistant
from rag.costs import calc_chunk, emi, forward, max_agreement_value, money, parse_amount
from rag.rates import Rates
from tests.conftest import FakeLLM

rates = Rates.load()


def test_parse_amounts():
    assert parse_amount("a 2 Cr flat") == 20_000_000
    assert parse_amount("budget ₹1.5 crore") == 15_000_000
    assert parse_amount("85 lakh") == 8_500_000
    assert parse_amount("no money here") is None


def test_money_format():
    assert money(17_900_000) == "1.79 Cr" and money(6_500_000) == "65.00 L"


def test_two_crore_ready_flat_in_mumbai():
    f = forward(20_000_000, other_mmr=False, ready=True)
    assert f["stamp_amt"] == 1_200_000 and f["reg"] == 30_000 and f["gst"] == 0
    assert f["ltv"] == 75 and f["loan"] == 15_000_000
    assert 129_000 < f["emi"] < 133_500  # about 1.30 lakh a month


def test_under_construction_adds_five_percent_gst_and_thane_pays_more_stamp_duty():
    f = forward(20_000_000, other_mmr=True, ready=False)
    assert f["gst"] == 1_000_000 and f["stamp_amt"] == 1_400_000


def test_affordable_flat_pays_one_percent_gst_and_small_registration_fee():
    f = forward(4_000_000, other_mmr=False, ready=False)
    assert f["gst"] == 40_000 and f["reg"] == 30_000
    assert forward(2_500_000, False, True)["reg"] == 25_000  # 1% below 30 lakh


def test_ltv_slabs():
    assert forward(3_000_000, False, True)["ltv"] == 90
    assert forward(8_000_000, False, True)["ltv"] == 80
    assert forward(20_000_000, False, True)["ltv"] == 75


def test_reverse_budget_never_exceeds_the_budget():
    v = max_agreement_value(20_000_000, False, True, 0.015)
    f = forward(v, False, True)
    assert abs(v + f["stamp_amt"] + f["reg"] + v * 0.015 - 20_000_000) < 5
    assert 1.8e7 < v < 1.9e7


def test_emi_matches_a_known_value():
    assert round(emi(10_000_000)) == 86_782


def test_chunk_only_for_cost_questions():
    assert calc_chunk("what is rera 2 cr", rates=rates) is None
    assert calc_chunk("2 bhk in andheri", rates=rates) is None
    assert calc_chunk("What will a 2 Cr flat actually cost me?", rates=rates) is not None


def test_place_decides_the_stamp_duty():
    assert "7%" in calc_chunk("cost of 1 cr flat in Kharghar", rates=rates).text.split("Place:")[1][:140]
    assert "assumed" not in calc_chunk("cost of 1 cr flat in Worli", rates=rates).text
    assert "assumed" in calc_chunk("cost of a 1 cr flat", rates=rates).text


def test_budget_wording_uses_the_reverse_calculation():
    text = calc_chunk("my all-in budget is 2 Cr", rates=rates).text
    assert "largest agreement value" in text


def test_assistant_uses_the_calculation(retriever):
    llm = FakeLLM(reply="All-in about 2.4 Cr [1].")
    result = Assistant(retriever, llm, rates=rates).answer("What will a 2 Cr flat actually cost me in Mumbai?")
    assert result["sources"][0]["name"].startswith("Cost calculation (computed by code)")
    assert "Stamp duty" in llm.calls[0][0]["content"]


def test_emi_question_treats_the_amount_as_the_loan():
    text = calc_chunk("EMI on 1 crore loan?", rates=rates).text
    assert "86,782" in text and "assumed" in text
    text = calc_chunk("EMI for 50 lakh loan at 9% for 15 years", rates=rates).text
    assert "9%" in text and "15 years" in text and "assumed" not in text


def test_emi_for_a_flat_price_still_gives_the_full_cost():
    assert "Ready flat" in calc_chunk("what will the emi be on a 2 Cr flat", rates=rates).text


def test_follow_up_uses_the_amount_from_the_rewritten_question(retriever):
    class Rewriter(FakeLLM):
        def complete(self, messages, **kw):
            self.calls.append(messages)
            return "EMI for a 1 crore loan at 9% for 15 years" if "Last message" in messages[-1]["content"] else "ok"
    hist = [{"role": "user", "content": "EMI on 1 crore loan?"}, {"role": "assistant", "content": "86,782"}]
    result = Assistant(retriever, Rewriter(), rates=rates).answer("what about at 9% for 15 years?", hist)
    assert result["sources"][0]["name"].startswith("Cost calculation")


def test_fair_price_check_compares_with_the_area_range():
    text = calc_chunk("Broker quotes 2.5 Cr for 650 sq ft in Andheri West. Is that fair?", rates=rates).text
    assert "38,462" in text
    assert "inside the listed range" in text or "above the top" in text
    assert "saleable" in text and "negotiate" in text


def test_fair_price_above_range_is_flagged():
    text = calc_chunk("Is 3 Cr for 500 sq ft in Dahisar a fair price?", rates=rates).text   # 60,000 vs 16,000-22,000
    assert "above the top" in text


def test_fair_price_without_a_known_area_asks_for_it():
    assert "Ask which locality" in calc_chunk("is 1 Cr for 500 sq ft fair?", rates=rates).text


def test_buy_vs_rent_is_computed_and_labelled():
    text = calc_chunk("Should I rent or buy a 1.2 Cr flat in Thane if I stay only 4 years?", rates=rates).text
    assert "Break-even" in text and "4 years" in text and "unverified" in text
    assert "Loan still owed" in text


def test_buy_vs_rent_break_even_rises_with_a_shorter_stay():
    import re
    def per_year(y):
        t = calc_chunk(f"rent or buy a 1 Cr flat in Mumbai, stay {y} years", rates=rates).text
        return float(re.search(r"or ([\d.]+)% a year", t).group(1))
    assert per_year(3) > per_year(10)


def test_all_in_cost_of_a_flat_is_a_forward_calculation_but_all_in_budget_is_reverse():
    assert "largest agreement value" not in calc_chunk("What is the all-in cost of a 2 Cr ready flat in Mumbai?", rates=rates).text
    assert "Ready flat with OC: stamp duty" in calc_chunk("What is the all-in cost of a 2 Cr ready flat in Mumbai?", rates=rates).text
    assert "largest agreement value" in calc_chunk("2 Cr all in, what can I buy?", rates=rates).text
    assert "largest agreement value" in calc_chunk("my budget is 2 Cr", rates=rates).text


def test_plain_rupee_amounts_are_understood():
    assert parse_amount("flat of ₹2,00,00,000") == 20_000_000
    assert parse_amount("Rs 85,00,000 flat") == 8_500_000
    assert parse_amount("2 Cr or ₹3,00,00,000") == 20_000_000      # units win over plain numbers
    assert calc_chunk("cost of a ₹2,00,00,000 flat in Mumbai", rates=rates) is not None


def test_emi_amount_is_the_loan_unless_it_names_a_flat_price():
    emi_of = lambda q: calc_chunk(q, rates=rates).text
    assert "EMI calculation done by code" in emi_of("EMI on a 50 lakh home loan")
    assert "EMI calculation done by code" in emi_of("emi for loan of 80 lakh")
    assert "EMI calculation done by code" in emi_of("EMI on 1 crore")
    assert "Ready flat with OC" in emi_of("EMI on the loan for a 2 Cr flat in Thane")
    assert "Ready flat with OC" in emi_of("what will the emi be on a 2 Cr flat")


@pytest.mark.parametrize("q", ["I have 1.5 Cr budget, what can I buy in Thane?", "What can I buy with 90 lakh in Kharghar?",
                               "I can spend 2 Cr in Worli", "my budget is 1.2 crore"])
def test_budget_phrases_use_the_reverse_calculation(q):
    c = calc_chunk(q, q, rates=None)
    assert c is not None and "all-in budget is" in c.text


def test_a_flat_price_is_not_treated_as_a_budget():
    c = calc_chunk("Can I afford a 2 Cr flat in Thane?", rates=None)
    assert c is not None and "all-in budget is" not in c.text


@pytest.mark.parametrize("q,income,lo,hi", [
    ("How much home loan can I get if my salary is 1 lakh per month?", "1,00,000", "46.09 L", "57.62 L"),
    ("I earn 80000 a month, how much loan will I get?", "80,000", "36.87 L", "46.09 L"),
    ("My salary is 12 LPA, loan eligibility?", "1,00,000", "46.09 L", "57.62 L"),
    ("Loan of 50 lakh, my salary 90k", "90,000", "41.48 L", "51.85 L"),
])
def test_loan_eligibility_from_salary(q, income, lo, hi):
    c = calc_chunk(q, rates=None)
    assert c.section == "Loan eligibility" and f"Monthly income {income}" in c.text and lo in c.text and hi in c.text


def test_eligibility_matches_the_emi_formula():
    c = calc_chunk("salary 60,000 per month home loan at 9% for 15 years")
    loan_low = 0.40 * 60_000 / emi(100_000, 9, 15) * 100_000
    assert money(loan_low) in c.text


def test_plain_emi_and_cost_questions_are_not_eligibility():
    assert calc_chunk("What is the EMI on a 50 lakh loan?").section == "EMI"
    assert calc_chunk("What will a 2 Cr flat cost in Thane?").section == "All-in cost"


def test_budget_with_a_named_place_gets_the_area_worked_out_in_code():
    rates = Rates.load()
    c = calc_chunk("I can spend 2 Cr in Worli", rates=rates)
    row = rates.find("Worli")[0]
    best = max_agreement_value(20_000_000, False, True, 0.01)
    assert f"{round(best / row.high):,} to {round(best / row.low):,} sq ft" in c.text


def test_budget_without_a_rate_row_forbids_the_model_from_dividing():
    c = calc_chunk("I have 1.5 Cr budget, what can I buy in Thane?", rates=Rates.load())
    assert "Do not convert this budget into square feet" in c.text
