from rag.assistant import tidy
from rag.costs import calc_chunk
from rag.money_guard import safe_answer, unsupported


def test_wrong_unit_conversion_is_caught():
    ctx = "Panvel overall: about 1.18 Cr (1,200 sq ft at 9,800 rupees per sq ft)"
    assert unsupported("about 1.18 crore (₹1,180 L)", ctx)
    assert not unsupported("about ₹1.18 Cr, or 118 lakh", ctx)


def test_model_multiplication_is_caught():
    assert unsupported("roughly ₹20.7 cr to ₹23.5 cr", "Karjat is 4,600 to 4,950 rupees per sq ft")


def test_rounding_ranges_and_rupee_digits_are_allowed():
    ctx = "about 2.42 Cr to 2.50 Cr. Registration 30,000 rupees. TDS about 2,00,000 rupees."
    assert not unsupported("₹2.42 – 2.5 crore, registration ₹30,000 and TDS ₹2 lakh", ctx)


def test_safe_answer_shows_code_figures_only():
    text = safe_answer(calc_chunk("1250 sq ft price in thane").text)
    assert "2.50 Cr" in text and "do not multiply" not in text
    assert "won't guess" in safe_answer(calc_chunk("500 sq yards plot price in Karjat").text)


def test_existing_emi_is_subtracted():
    text = calc_chunk("salary 80k, existing emi 15k, loan eligibility?").text
    assert "17,000 to 25,000" in text and "subtracting the existing EMI" in text


def test_long_citation_marks_are_cleaned():
    assert tidy("Thane【1†L1-L3】") == "Thane[1]"
