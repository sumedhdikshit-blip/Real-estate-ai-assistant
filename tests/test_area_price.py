from pathlib import Path

from rag.area_price import DATED, places
from rag.costs import calc_chunk

KB = Path(__file__).resolve().parent.parent / "knowledge"


def test_1250_sq_ft_in_thane_is_crores_not_lakhs():
    for q in ["1250 sq ft price in thane", "1250 sqft thane", "what is the price of 1,250 sq ft flat in Thane?"]:
        text = calc_chunk(q).text
        assert "2.42 Cr to 2.50 Cr" in text or "2.43 Cr to 2.50 Cr" in text, text
        assert "25.00 Cr" not in text and "25.00 L" not in text


def test_longer_place_names_win():
    assert [p[0] for p in places("rate in new panvel")] == ["New Panvel"]
    assert [p[0] for p in places("kalyan west flat")] == ["Kalyan West"]
    assert [p[0] for p in places("2bhk on Ghodbunder Road")] == ["Ghodbunder Road, Thane"]


def test_unknown_place_gets_no_total():
    text = calc_chunk("what is the price of 1000 sq ft in Pune").text
    assert "do not estimate a total" in text and "about" not in text.split("\n", 1)[1].split("No rate")[0]


def test_area_without_place_or_price_word_is_ignored():
    assert calc_chunk("how do I convert 1000 sq ft carpet to super built up") is None


def test_dated_rates_match_the_knowledge_files():
    docs = " ".join(p.read_text(encoding="utf-8") for p in KB.glob("*.md")).replace(",", "")
    missing = sorted({str(v) for _, low, high in DATED.values() for v in (low, high) if str(v) not in docs})
    assert missing == []
