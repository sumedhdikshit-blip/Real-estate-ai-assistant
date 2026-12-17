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


def test_amounts_written_the_indian_way():
    from rag.costs import parse_amount
    assert parse_amount("flat of 1 crore 20 lakh") == 12_000_000
    assert parse_amount("2 cr 25 lakh flat") == 22_500_000
    assert parse_amount("flat for 75,00,000") == 7_500_000
    assert parse_amount("1,250 sq ft flat") is None


def test_other_units_and_ranges():
    assert "2.09 Cr to 2.15 Cr" in calc_chunk("100 sq m flat in Thane").text
    assert "2.33 Cr" in calc_chunk("1.2k sqft price in Thane").text
    assert "1.94 Cr to 2.40 Cr" in calc_chunk("1000 to 1200 sq ft in Thane price").text
    assert "do not apply to plots" in calc_chunk("500 sq yards plot price in Karjat").text


def test_months_and_female_buyer():
    assert "10 years" in calc_chunk("loan emi 30 lakh 7.5% 120 months").text
    assert "35,611" in calc_chunk("loan emi 30 lakh 7.5% 120 months").text
    assert "stamp duty 6.00 L" in calc_chunk("stamp duty for a woman buying a 1 cr flat in Thane").text
