"""Catch money figures the model made up.

A language model can copy a figure correctly and still mangle it ("1.18 Cr" also written as "1,180 L"),
or multiply a rate by an area and be 1000 times out. Every rupee amount in an answer must appear in
what the model was given; if one does not, the answer is not shown.
"""
from __future__ import annotations

import re

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
UNIT_AMOUNT = re.compile(_NUM + r"\s*(?:(?:-|–|—|to)\s*(?:₹\s*)?" + _NUM + r"\s*)?(crores?|cr\b|lakhs?|lacs?|l\b|करोड़|लाख)", re.I)
RUPEE_FIGURE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{2,3})+|\d{6,})(?![\d,]|\.\d)")


def amounts(text: str) -> list[float]:
    """Every money amount in the text, in lakh."""
    text = re.sub("[\u00a0\u202f\u2009]", " ", text)
    found = []
    for m in UNIT_AMOUNT.finditer(text):
        mult = 100 if m.group(3).lower().startswith(("c", "क")) else 1
        found += [float(g.replace(",", "")) * mult for g in (m.group(1), m.group(2)) if g]
    for m in RUPEE_FIGURE.finditer(text):
        rupees = int(m.group(1).replace(",", ""))
        if rupees >= 100_000 and not UNIT_AMOUNT.match(text, m.start()):
            found.append(rupees / 100_000)
    return found


def unsupported(answer: str, context: str) -> list[float]:
    """Amounts (in lakh) in the answer that are nowhere in the context, allowing for rounding."""
    known = amounts(context)
    return [v for v in amounts(answer) if not any(abs(v - k) <= max(0.05, 0.03 * k) for k in known)]


def safe_answer(calc_text: str | None) -> str:
    """Shown when the model keeps producing figures that cannot be traced."""
    lines = [ln for ln in (calc_text or "").splitlines() if ln.startswith("- ")]
    if lines:
        return ("Here are the figures worked out in code [1]:\n\n" + "\n".join(lines) +
                "\n\nThese exclude anything not listed. Please confirm current rates before deciding.")
    return ("I can't give a reliable total for this, so I won't guess. The rates I have are asking prices for flats, "
            "not plots or land. Ask me about a flat in a named area, for example \"1000 sq ft flat in Thane\".")
