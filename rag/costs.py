"""All-in cost and EMI calculator.

Money maths is done in code, never by the language model: the model is only given the
finished numbers and told to quote them. All rates below were supplied by the project owner
and are NOT independently verified. Stamp duty, cess and GST rules change, so each answer
tells the user to confirm with a registered lawyer or CA.
"""
from __future__ import annotations

import re

from .chunking import Chunk
from .rates import Rates, inr

# ---- rates (owner-supplied, unverified) ---------------------------------------------
STAMP_MUMBAI = 6.0        # %, BMC limits
STAMP_OTHER_MMR = 7.0     # %, Thane, Navi Mumbai, Mira-Bhayandar, Kalyan-Dombivli, Vasai-Virar
FEMALE_DISCOUNT = 1.0     # % off for a sole female buyer
REG_CAP = 30_000
REG_PERCENT_BELOW = 1.0   # % when value is up to 30 lakh
GST_UC = 5.0
GST_AFFORDABLE = 1.0      # up to 45 lakh
AFFORDABLE_LIMIT = 45 * 100_000
EXTRAS_UC = (8 * 100_000, 25 * 100_000)   # parking, clubhouse, society, advance maintenance
BROKERAGE_RESALE = (1.0, 2.0)             # %
TDS_THRESHOLD = 50 * 100_000
INTEREST = 8.5            # % a year
YEARS = 20

OTHER_MMR_WORDS = ["thane", "navi mumbai", "vashi", "nerul", "panvel", "kharghar", "seawoods", "airoli",
                   "ulwe", "kalyan", "dombivli", "badlapur", "mira road", "bhayandar", "vasai", "virar",
                   "ghodbunder", "majiwada", "kolshet", "kamothe", "taloja", "belapur", "ghansoli"]
INTENT_WORDS = ["cost", "all in", "allin", "stamp", "registration", "emi", "total", "actually", "pay",
                "afford", "budget", "loan", "down payment", "tax", "gst"]
REVERSE_WORDS = ["all in", "allin", "including everything", "including all", "inclusive", "final budget",
                 "total budget", "max budget", "my budget", "budget is", "budget of"]

AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|lac|l)\b", re.I)


def parse_amount(text: str) -> int | None:
    """'2 Cr' -> 20000000, '85 lakh' -> 8500000. First amount in the text."""
    m = AMOUNT.search(text.replace(",", ""))
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).lower()
    return round(n * (10_000_000 if unit.startswith("cr") else 100_000))


def money(n: float) -> str:
    """Rupees in lakh/crore: 17850000 -> '1.79 Cr', 6500000 -> '65.00 L'."""
    n = float(n)
    return f"{n / 1e7:.2f} Cr" if n >= 1e7 else f"{n / 1e5:.2f} L"


def registration(value: float) -> float:
    return value * REG_PERCENT_BELOW / 100 if value <= 30 * 100_000 else REG_CAP


def gst_percent(value: float, ready: bool) -> float:
    if ready:
        return 0.0
    return GST_AFFORDABLE if value <= AFFORDABLE_LIMIT else GST_UC


def emi(loan: float, rate: float = INTEREST, years: int = YEARS) -> float:
    r, n = rate / 1200, years * 12
    return loan * r * (1 + r) ** n / ((1 + r) ** n - 1)


def ltv_percent(value: float) -> int:
    """RBI slabs depend on the loan size, so work out the biggest loan that fits."""
    if value * 0.90 <= 30 * 100_000:
        return 90
    if value * 0.80 <= 75 * 100_000:
        return 80
    return 75


def forward(value: float, other_mmr: bool, ready: bool, female: bool = False) -> dict:
    stamp = (STAMP_OTHER_MMR if other_mmr else STAMP_MUMBAI) - (FEMALE_DISCOUNT if female else 0)
    stamp_amt = value * stamp / 100
    reg = registration(value)
    gst = value * gst_percent(value, ready) / 100
    lo, hi = (EXTRAS_UC if not ready else (value * BROKERAGE_RESALE[0] / 100, value * BROKERAGE_RESALE[1] / 100))
    base = value + stamp_amt + reg + gst
    ltv = ltv_percent(value)
    loan = value * ltv / 100
    return dict(stamp=stamp, stamp_amt=stamp_amt, reg=reg, gst=gst, extras=(lo, hi),
                all_in=(base + lo, base + hi), ltv=ltv, loan=loan, emi=emi(loan),
                own_money=(base + lo - loan, base + hi - loan), tds=value * 0.01 if value > TDS_THRESHOLD else 0)


def max_agreement_value(budget: float, other_mmr: bool, ready: bool, extras: float, female: bool = False) -> float:
    """Largest agreement value whose all-in cost fits the budget (found by bisection)."""
    lo, hi = 0.0, budget
    for _ in range(60):
        mid = (lo + hi) / 2
        f = forward(mid, other_mmr, ready, female)
        cost = mid + f["stamp_amt"] + f["reg"] + f["gst"] + (extras if not ready else mid * extras)
        lo, hi = (mid, hi) if cost <= budget else (lo, mid)
    return lo


def _looks_like_other_mmr(text: str, rates: Rates | None) -> bool | None:
    t = text.lower()
    if any(w in t for w in OTHER_MMR_WORDS):
        return True
    if rates:
        rows = rates.find(text)
        if rows:
            return any(r.region.lower().startswith("thane") for r in rows)
    return False if "mumbai" in t else None


def calc_chunk(*texts: str, rates: Rates | None = None) -> Chunk | None:
    """A passage of finished numbers when the question is about the cost of a flat, else None."""
    text = " ".join(t for t in texts if t)
    amount = parse_amount(text)
    low = text.lower().replace("-", " ")
    if not amount or not any(w in low for w in INTENT_WORDS):
        return None

    if re.search(r"\bemi\b", low) and "loan" in low or re.search(r"\bemi\b", low) and not any(
            w in low for w in ("flat", "property", "home", "house")):
        return _emi_chunk(amount, low)

    other = _looks_like_other_mmr(text, rates)
    assumed = other is None
    other = bool(other)
    stamp_label = f"{STAMP_OTHER_MMR if other else STAMP_MUMBAI:g}%"
    where = "Thane / Navi Mumbai / other MMR" if other else "Mumbai (BMC limits)"
    reverse = any(w in low for w in REVERSE_WORDS)
    lines = [f"Cost calculation done by code, not by the language model. Place: {where}"
             + (" (assumed, because none was named; Thane and Navi Mumbai use 7%)" if assumed else "")
             + f". Stamp duty {stamp_label} (1% less for a sole female buyer), registration "
             f"1% up to 30 lakh else 30,000 rupees, GST 5% on under-construction flats (1% if up to 45 lakh), "
             f"0% on ready flats with an Occupation Certificate (OC)."]

    if reverse:
        lines.append(f"The user's all-in budget is {money(amount)}. The largest agreement value that fits:")
        for label, ready, extras in (("Ready flat with OC (extras = 1% to 2% brokerage if resale)", True, (0.01, 0.02)),
                                     ("Under-construction (extras 8 L to 25 L)", False, EXTRAS_UC)):
            best = max_agreement_value(amount, other, ready, extras[1] if ready else extras[1])
            most = max_agreement_value(amount, other, ready, extras[0] if ready else extras[0])
            lines.append(f"- {label}: agreement value about {money(best)} to {money(most)}.")
    else:
        lines.append(f"Flat agreement value: {money(amount)}.")
        for label, ready in (("Ready flat with OC", True), ("Under-construction", False)):
            f = forward(amount, other, ready)
            extra_name = "brokerage if resale (1% to 2%)" if ready else "builder extras (parking, clubhouse, society, advance maintenance)"
            lines.append(
                f"- {label}: stamp duty {money(f['stamp_amt'])}, registration {inr(round(f['reg']))} rupees, "
                f"GST {money(f['gst'])}, {extra_name} {money(f['extras'][0])} to {money(f['extras'][1])}. "
                f"All-in cost about {money(f['all_in'][0])} to {money(f['all_in'][1])}.")
        f = forward(amount, other, ready=True)
        lines.append(f"Loan at the RBI limit for this size: {f['ltv']}% of value, about {money(f['loan'])}. "
                     f"EMI about {inr(round(f['emi']))} rupees a month at {INTEREST}% for {YEARS} years. "
                     f"Own money needed up front is about {money(f['own_money'][0])} to {money(f['own_money'][1])} "
                     f"for a ready flat.")
        if f["tds"]:
            lines.append(f"Buyer must also deduct 1% TDS (about {inr(round(f['tds']))} rupees) from the seller's payment, "
                         f"because the value is above 50 lakh.")
    lines.append("These rates were supplied by the project owner and are not independently verified. Stamp duty, "
                 "cess and GST rules change: confirm final figures with a registered property lawyer or a Chartered Accountant.")
    return Chunk(id="calc#1", doc_id="calc", title="Cost calculation (computed by code)", section="All-in cost",
                 text="\n".join(lines), source="costs.py",
                 description="All-in cost, EMI and TDS worked out in code from owner-supplied rates")


def _emi_chunk(loan: float, low: str) -> Chunk:
    """The user asked about the EMI of a loan amount: treat the amount as the loan itself."""
    rate_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", low)
    year_m = re.search(r"(\d+)\s*(?:years?|yrs?|y)\b", low)
    rate = float(rate_m.group(1)) if rate_m else INTEREST
    years = int(year_m.group(1)) if year_m else YEARS
    e = emi(loan, rate, years)
    total = e * years * 12
    said = []
    if not rate_m: said.append(f"interest {INTEREST}% assumed")
    if not year_m: said.append(f"{YEARS} years assumed")
    text = (f"EMI calculation done by code, not by the language model. Loan amount {money(loan)}, interest {rate:g}% a year, "
            f"{years} years" + (f" ({'; '.join(said)})" if said else "") + f". EMI about {inr(round(e))} rupees a month. "
            f"Total paid over the loan about {money(total)}, of which interest is about {money(total - loan)}. "
            "The real rate depends on the bank and your credit profile: confirm with the lender.")
    return Chunk(id="calc#2", doc_id="calc", title="Cost calculation (computed by code)", section="EMI",
                 text=text, source="costs.py", description="EMI worked out in code")
