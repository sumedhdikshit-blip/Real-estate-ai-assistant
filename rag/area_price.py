"""Price of a flat from its area: rate x square feet, worked out in code.

The language model must never do this multiplication: it once answered "1250 sq ft in Thane"
with lakhs where crores were due. The dated ranges below are the same ones as in
knowledge/mmr_area_price_comparison.md and the area snapshots (tests/test_area_price.py checks this).
"""
from __future__ import annotations

import re

from .chunking import Chunk

# place name -> (label, low, high) in rupees per sq ft, asking prices, 2026
DATED = {
    "navi mumbai": ("Navi Mumbai, Ulwe to Vashi", 14500, 33350),
    "worli": ("Worli and South Mumbai", 45000, 70000), "south mumbai": ("Worli and South Mumbai", 45000, 70000),
    "bandra west": ("Bandra West", 40000, 65000), "bandra": ("Bandra", 40000, 65000),
    "andheri west": ("Andheri West", 38000, 41500), "andheri east": ("Andheri East", 31600, 31600),
    "andheri": ("Andheri", 31600, 41500), "powai": ("Powai", 40000, 42000), "borivali": ("Borivali East", 35000, 35000),
    "chembur": ("Chembur", 32650, 32650), "ghatkopar": ("Ghatkopar", 28000, 31800), "mulund": ("Mulund", 28000, 28800),
    "thane": ("Thane city", 19400, 20000), "majiwada": ("Majiwada, Thane", 20200, 20250),
    "kolshet": ("Kolshet Road, Thane", 20150, 20650), "ghodbunder": ("Ghodbunder Road, Thane", 15450, 16250),
    "vashi": ("Vashi", 28550, 33350), "nerul": ("Nerul", 28000, 32800), "airoli": ("Airoli", 21000, 24000),
    "kharghar": ("Kharghar", 17750, 18500), "ulwe": ("Ulwe", 14500, 14850),
    "bhayandar": ("Bhayandar", 16500, 18350), "mira road": ("Mira Road", 11700, 16900),
    "vasai": ("Vasai", 8550, 8550), "virar": ("Virar", 8250, 8250),
    "dombivli": ("Dombivli", 8700, 12150), "kalyan west": ("Kalyan West", 10950, 10950),
    "kalyan east": ("Kalyan East", 9150, 9250), "shahad": ("Shahad", 9150, 9250),
    "shilphata": ("Kalyan Shilphata Road", 8400, 8400), "kalyan": ("Kalyan", 9150, 10950),
    "badlapur": ("Badlapur", 7100, 7100), "ambernath": ("Ambernath", 6950, 6950),
    "new panvel": ("New Panvel", 14450, 14450), "old panvel": ("Old Panvel", 12850, 12850),
    "panvel": ("Panvel overall", 9800, 9800), "taloja": ("Taloja", 11750, 11750),
    "bhiwandi": ("Bhiwandi", 6000, 9000), "palghar": ("Palghar", 5900, 8500), "boisar": ("Boisar", 5300, 5750),
    "karjat": ("Karjat", 4600, 4950), "khopoli": ("Khopoli", 4700, 4700),
}
PRICE_WORDS = re.compile(r"\b(?:price|prices|cost|costs|rate|rates|how much|worth|value|buy)\b", re.I)


def places(text: str) -> list[tuple[str, int, int]]:
    """Dated places named in the text. Longer names win, so "new panvel" is not also "panvel"."""
    left = " " + " ".join(re.findall(r"[a-z]+", text.lower())) + " "
    found: dict[str, tuple[str, int, int]] = {}
    for name in sorted(DATED, key=len, reverse=True):
        if f" {name} " in left or (name in ("ghodbunder", "kolshet", "shilphata") and name in left):
            found.setdefault(DATED[name][0], DATED[name])
            left = left.replace(name, " ")
    return list(found.values())


def area_price_chunk(sizes: list[float], text: str, money, inr, rates=None) -> Chunk | None:
    """A passage of finished totals for "<area> in <place>", else None. Two sizes mean a range."""
    small, big = min(sizes), max(sizes)
    plot = re.search(r"\b(?:plot|land)\b", text, re.I) is not None
    named = places(text)[:4]
    listed = []
    if not named and rates:
        listed = [(r.locality, r.low, r.high) for r in rates.find(text)[:3] if r.low and r.high]
    if not named and not listed and not PRICE_WORDS.search(text):
        return None
    size = inr(round(small)) if small == big else f"{inr(round(small))} to {inr(round(big))}"
    lines = [f"Price estimate done by code, not by the language model, for a flat of {size} sq ft. "
             "Quote these totals exactly, keeping Cr (crore) and L (lakh) as written, and do not multiply anything yourself."]
    if plot:
        lines.append("These are flat rates and do not apply to plots or land. Say that no plot rate is available and do not estimate a total.")
        named, listed = [], []
    for label, low, high in named or listed:
        source = "2026 asking prices" if named else "unverified list, source and date unknown"
        rate = inr(low) if low == high else f"{inr(low)} to {inr(high)}"
        total = money(small * low) if (small, low) == (big, high) else f"{money(small * low)} to {money(big * high)}"
        lines.append(f"- {label}: about {total} ({size} sq ft at {rate} rupees per sq ft; {source}).")
    if named and rates:  # also total the unverified list, so the model has no reason to multiply it itself
        for r in rates.find(text)[:2]:
            if r.low and r.high:
                lines.append(f"- {r.locality} on the unverified list (source and date unknown): about {money(small * r.low)} "
                             f"to {money(big * r.high)}.")
    if named or listed:
        lines.append("This assumes the rate and the area are on the same basis. Ask whether the area is RERA carpet or "
                     "saleable (super built-up). Stamp duty, registration, GST and parking are extra.")
    elif not plot:
        lines.append("No rate is available for the place asked about. Ask which area in the Mumbai region they mean, "
                     "and do not estimate a total.")
    return Chunk(id="calc#4", doc_id="calc", title="Cost calculation (computed by code)", section="Price for this area",
                 text="\n".join(lines), source="costs.py", description="Rate times square feet, worked out in code")
