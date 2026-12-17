"""All-in cost and EMI calculator.

Money maths is done in code, never by the language model: the model is only given the
finished numbers and told to quote them. All rates below were supplied by the project owner
and are NOT independently verified. Stamp duty, cess and GST rules change, so each answer
tells the user to confirm with a registered lawyer or CA.
"""
from __future__ import annotations

import re

from .area_price import area_price_chunk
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
# "I have 1.5 Cr budget", "my budget is ...", "I can spend 1.5 Cr", "what can I buy with 90 lakh"
BUDGET_PHRASE = re.compile(r"(?:cr|crore|crores|lakh|lakhs|lac|lacs)\.?\s+budget|\bbudget\s*(?:is|of|:|=)|\bcan\s+spend\b"
                           r"|\bwhat\s+(?:can|could)\s+i\s+(?:buy|get)\b|\bhow\s+big\s+a\s+flat\b", re.I)
REVERSE_WORDS = ["all in", "allin", "including everything", "including all", "inclusive", "final budget",
                 "total budget", "max budget", "my budget", "budget is", "budget of"]

_NUM = r"(\d+(?:\.\d+)?)\s*(k\b)?"
_UNIT = (r"(?:(?P<ft>sq\.?\s*ft|sqft|sft|square\s*f(?:ee|oo)t)"
         r"|(?P<m>sq\.?\s*(?:m|mtrs?|meters?|metres?)\b|sqm\b|square\s*met(?:er|re)s?)"
         r"|(?P<yd>sq\.?\s*(?:yd|yards?)\b|square\s*yards?|gaj\b))")
AREA = re.compile(rf"(?:{_NUM}\s*(?:to|-)\s*)?{_NUM}\s*{_UNIT}", re.I)
SQFT_PER = {"ft": 1.0, "m": 10.7639, "yd": 9.0}
INDIAN_NUMBER = re.compile(r"(?<![\d,.])\d{1,2}(?:,\d{2})*,\d{3}(?![\d,])")  # 75,00,000
COMPOUND = re.compile(r"(\d+(?:\.\d+)?)\s*(?:crores?|cr)\.?\s*(?:and\s*)?(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|lac)\b", re.I)
FEMALE = re.compile(r"\b(?:woman|women|female|lady|wife|mahila)\b", re.I)


def areas(text: str) -> list[float]:
    """The first size mentioned, in square feet: "100 sq m" -> [1076], "1000 to 1200 sqft" -> [1000, 1200]."""
    m = AREA.search(re.sub(r"(?<=\d),(?=\d)", "", text))
    if not m:
        return []
    unit = next(u for u in SQFT_PER if m.group(u))
    pairs = [(m.group(1), m.group(2)), (m.group(3), m.group(4))]
    return [float(n) * (1000 if k else 1) * SQFT_PER[unit] for n, k in pairs if n]
FAIR_WORDS = ["fair", "overpriced", "over priced", "reasonable", "worth", "good price", "good deal", "quote", "quoting",
              "asking", "negotiat", "expensive", "cheap", "market rate", "overcharg"]
LOADING = (1.30, 1.45)    # saleable area is about 1.30 to 1.45 times carpet
RESALE_DISCOUNT = (5, 10)  # typical room to negotiate on resale, %

BUYRENT = re.compile(r"rent\w*\s+(?:or|vs\.?|versus)\s+buy|buy\w*\s+(?:or|vs\.?|versus)\s+rent|rent\s+instead|renting\s+vs|buy\s+vs", re.I)
DEFAULT_YIELD = 3.5       # % gross rental yield used when none is given (unverified)
SELL_COST = 1.0           # % brokerage when selling, simple assumption

RUPEES = re.compile(r"(?:₹|rs\.?|inr|rupees)\s*(\d[\d,]{5,})", re.I)
AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|lac|l)\b", re.I)


def parse_amount(text: str) -> int | None:
    """'2 Cr' -> 20000000, '85 lakh' -> 8500000. First amount in the text."""
    flat = text.replace(",", "")
    m = AMOUNT.search(flat)
    both = COMPOUND.search(flat)  # "1 crore 20 lakh" is one amount
    if both and m and both.start() == m.start():
        return round(float(both.group(1)) * 10_000_000 + float(both.group(2)) * 100_000)
    if not m:
        grouped = INDIAN_NUMBER.search(text)
        if grouped and int(grouped.group().replace(",", "")) >= 100_000:
            return int(grouped.group().replace(",", ""))
        plain = RUPEES.search(text)  # "₹2,00,00,000" or "Rs 85,00,000"
        return int(plain.group(1).replace(",", "")) if plain else None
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
    elig = _eligibility_chunk(text)
    if elig:
        return elig
    amount = parse_amount(text)
    low = text.lower().replace("-", " ")
    if not amount:
        sized = areas(text)
        if sized:  # "1250 sq ft in Thane": rate x area is worked out here, never by the model
            return area_price_chunk(sized, text, money, inr, rates)
    if not amount or not (any(w in low for w in INTENT_WORDS + FAIR_WORDS) or BUYRENT.search(text)
                         or BUDGET_PHRASE.search(low)):
        return None

    if BUYRENT.search(text):
        y = re.search(r"(\d+)\s*(?:years?|yrs?)\b", low)
        return _buy_vs_rent_chunk(amount, int(y.group(1)) if y else 5, text, rates)

    sized = areas(text)
    if sized and any(w in low for w in FAIR_WORDS):
        return _fair_price_chunk(amount, sized[-1], text, rates)

    if re.search(r"\bemi\b", low):
        # "EMI on a 50 lakh home loan" / "loan of 50 lakh" / "EMI on 1 crore": the amount is the loan.
        # "EMI on the loan for a 2 Cr flat": the amount is the flat price, so show the full cost with its loan.
        amount_is_loan = re.search(r"(?:cr|crores?|lakhs?|lacs?|\d)\s*(?:rupees\s*)?(?:home\s+|housing\s+)?loan", low) \
            or re.search(r"loan\s+(?:of|for|amount)?\s*[₹rs. ]*\d", low)
        names_a_flat = any(w in low for w in ("flat", "property", "house", "apartment"))
        if amount_is_loan or not names_a_flat:
            return _emi_chunk(amount, low)

    other = _looks_like_other_mmr(text, rates)
    assumed = other is None
    other = bool(other)
    stamp_label = f"{STAMP_OTHER_MMR if other else STAMP_MUMBAI:g}%"
    where = "Thane / Navi Mumbai / other MMR" if other else "Mumbai (BMC limits)"
    # "all in cost of a 2 Cr flat" asks for the cost of a flat; "2 Cr all in" or "budget is 2 Cr" is a budget.
    asks_cost = re.search(r"all in (cost|price|expense|amount|charges)", low) is not None
    reverse = BUDGET_PHRASE.search(low) is not None or any(w in low for w in REVERSE_WORDS if w not in ("all in", "allin")) or (
        any(w in low for w in ("all in", "allin")) and not asks_cost)
    female = FEMALE.search(text) is not None
    if female:
        stamp_label = f"{(STAMP_OTHER_MMR if other else STAMP_MUMBAI) - FEMALE_DISCOUNT:g}% (the sole female buyer rate, already applied)"
    lines = [f"Cost calculation done by code, not by the language model. Place: {where}"
             + (" (assumed, because none was named; Thane and Navi Mumbai use 7%)" if assumed else "")
             + f". Stamp duty {stamp_label}" + ("" if female else " in total") + f", registration "
             f"1% up to 30 lakh else 30,000 rupees, GST 5% on under-construction flats (1% if up to 45 lakh), "
             f"0% on ready flats with an Occupation Certificate (OC)."]

    if reverse:
        lines.append(f"The user's all-in budget is {money(amount)}. The largest agreement value that fits:")
        for label, ready, extras in (("Ready flat with OC (extras = 1% to 2% brokerage if resale)", True, (0.01, 0.02)),
                                     ("Under-construction (extras 8 L to 25 L)", False, EXTRAS_UC)):
            best = max_agreement_value(amount, other, ready, extras[1], female)
            most = max_agreement_value(amount, other, ready, extras[0], female)
            lines.append(f"- {label}: agreement value about {money(best)} to {money(most)}.")
        rows = rates.find(text) if rates else []
        if len(rows) == 1 and rows[0].low and rows[0].high:
            r = rows[0]                         # area from the unverified rate list, worked out here in code
            ready_best = max_agreement_value(amount, other, True, 0.01, female)
            lines.append(f"Using the unverified {r.locality} rate of {inr(r.low)} to {inr(r.high)} rupees per sq ft, a ready flat "
                         f"of agreement value {money(ready_best)} would be about {round(ready_best / r.high):,} to "
                         f"{round(ready_best / r.low):,} sq ft (the list does not say whether this is carpet or saleable area).")
        else:
            lines.append("Do not convert this budget into square feet and do not divide it by a price per sq ft: no single "
                         "rate applies. Ask the user which area and flat size they want.")
    else:
        lines.append(f"Flat agreement value: {money(amount)}.")
        for label, ready in (("Ready flat with OC", True), ("Under-construction", False)):
            f = forward(amount, other, ready, female)
            extra_name = "brokerage if resale (1% to 2%)" if ready else "builder extras (parking, clubhouse, society, advance maintenance)"
            lines.append(
                f"- {label}: stamp duty {money(f['stamp_amt'])}, registration {inr(round(f['reg']))} rupees, "
                f"GST {money(f['gst'])}, {extra_name} {money(f['extras'][0])} to {money(f['extras'][1])}. "
                f"All-in cost about {money(f['all_in'][0])} to {money(f['all_in'][1])}.")
        f = forward(amount, other, ready=True, female=female)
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


INCOME_WORD = re.compile(r"\b(?:salary|income|earn|earning|earns|take[- ]home|ctc|lpa)\b")
LOAN_WORD = re.compile(r"\b(?:loan|emi|eligib\w*|borrow)\b")
INCOME_AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lpa|lakhs?|lacs?|l|cr|crores?)?(?![\w%])", re.I)
_EMI_NUM = r"(?:rs\.?|₹)?\s*(\d+(?:\.\d+)?)\s*(k\b|thousand|lakhs?|lacs?|l\b)?"
EXISTING_EMI = [re.compile(p) for p in (
    r"(?:existing|current|other|running|old)\s+(?:loan\s+)?emis?\s*(?:of|is|are|:)?\s*" + _EMI_NUM,
    r"already\s+pay(?:ing)?\s+(?:an?\s+)?(?:emis?\s+(?:of\s+)?)?" + _EMI_NUM,
    _EMI_NUM + r"\s+(?:as\s+)?(?:existing|current|other)\s+emis?")]


def _existing_emi(low: str) -> float:
    """Monthly EMI the person already pays, or 0."""
    for pattern in EXISTING_EMI:
        m = pattern.search(low.replace(",", ""))
        if m:
            n, unit = float(m.group(1)), m.group(2) or ""
            return n * (1_000 if unit in ("k", "thousand") else 100_000 if unit else 1)
    return 0.0


EMI_SHARE = (0.40, 0.50)  # lenders often keep total EMIs within about 40% to 50% of monthly income (rule of thumb)


def _income(text: str) -> float | None:
    """Monthly income in rupees from '80000', '80k', '1.2 lakh' (yearly if the text says per year / LPA)."""
    low = text.lower().replace(",", "")
    word = INCOME_WORD.search(low)
    # the number right after "salary"/"income" wins ("loan of 50 lakh, my salary 90k"), then any number before it
    ordered = list(INCOME_AMOUNT.finditer(low, word.end() if word else 0)) + list(INCOME_AMOUNT.finditer(low[:word.start()] if word else ""))
    for m in ordered:
        n, unit = float(m.group(1)), (m.group(2) or "").lower()
        if unit in ("k", "thousand"): n *= 1_000
        elif unit == "lpa": n *= 100_000
        elif unit.startswith(("lakh", "lac")) or unit == "l": n *= 100_000
        elif unit.startswith(("cr", "crore")): n *= 10_000_000
        elif n < 1000: continue          # "20 years", "8.5": not an income
        if re.search(r"per\s+(?:year|annum)|a\s+year|annual|\blpa\b|\bpa\b", low): n /= 12
        return n
    return None


def _eligibility_chunk(text: str) -> Chunk | None:
    """'How much loan can I get on a 1 lakh salary?': EMI budget of 40-50% of income, turned into a loan amount."""
    low = text.lower()
    if not (INCOME_WORD.search(low) and LOAN_WORD.search(low)):
        return None
    income = _income(text)
    if not income:
        return None
    rate_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", low)
    year_m = re.search(r"(\d+)\s*(?:years?|yrs?)\b", low)
    rate = float(rate_m.group(1)) if rate_m else INTEREST
    years = int(year_m.group(1)) if year_m else YEARS
    existing = _existing_emi(low)
    lo_emi, hi_emi = (max(0.0, income * share - existing) for share in EMI_SHARE)
    per_lakh = emi(100_000, rate, years)
    lo_loan, hi_loan = lo_emi / per_lakh * 100_000, hi_emi / per_lakh * 100_000
    text_out = (f"Loan eligibility estimate done by code, not by the language model. Monthly income {inr(round(income))} rupees. "
                f"Rule of thumb: lenders often keep total EMIs within about 40% to 50% of monthly income, so the EMI budget is about "
                f"{inr(round(lo_emi))} to {inr(round(hi_emi))} rupees a month" + (f" after subtracting the existing EMI of {inr(round(existing))} rupees. "
                                                                if existing else " (less if you already pay other EMIs). ") +
                f"At {rate:g}% for {years} years" + ("" if rate_m else f" ({INTEREST}% assumed)") + f", that supports a loan of about "
                f"{money(lo_loan)} to {money(hi_loan)}. Each bank sets its own limit using income, age, credit score and existing "
                "EMIs, and the down payment (at least 10% to 25% of the property value) is extra. Confirm with the lender.")
    return Chunk(id="calc#3", doc_id="calc", title="Cost calculation (computed by code)", section="Loan eligibility",
                 text=text_out, source="costs.py", description="Loan eligibility worked out in code")


def _emi_chunk(loan: float, low: str) -> Chunk:
    """The user asked about the EMI of a loan amount: treat the amount as the loan itself."""
    rate_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", low)
    year_m = re.search(r"(\d+)\s*(?:years?|yrs?|y)\b", low)
    rate = float(rate_m.group(1)) if rate_m else INTEREST
    month_m = re.search(r"(\d+)\s*months?\b", low)
    if year_m:
        years = int(year_m.group(1))
    elif month_m and int(month_m.group(1)) >= 12:
        years = int(month_m.group(1)) / 12
    else:
        years = YEARS
    e = emi(loan, rate, years)
    total = e * years * 12
    said = []
    if not rate_m: said.append(f"interest {INTEREST}% assumed")
    if not year_m and years == YEARS: said.append(f"{YEARS} years assumed")
    text = (f"EMI calculation done by code, not by the language model. Loan amount {money(loan)}, interest {rate:g}% a year, "
            f"{years:g} years" + (f" ({'; '.join(said)})" if said else "") + f". EMI about {inr(round(e))} rupees a month. "
            f"Total paid over the loan about {money(total)}, of which interest is about {money(total - loan)}. "
            "The real rate depends on the bank and your credit profile: confirm with the lender.")
    return Chunk(id="calc#2", doc_id="calc", title="Cost calculation (computed by code)", section="EMI",
                 text=text, source="costs.py", description="EMI worked out in code")


def _fair_price_chunk(price: float, sqft: float, text: str, rates: Rates | None) -> Chunk:
    """Compare a quoted price with the area's range. Price and area basis come from the user."""
    psf = price / sqft
    lines = [f"Fair-price check done by code, not by the language model. Quoted price {money(price)} for {inr(round(sqft))} sq ft "
             f"is about {inr(round(psf))} rupees per sq ft."]
    rows = rates.find(text) if rates else []
    if rows:
        for r in rows[:2]:
            lo, hi = r.low, r.high
            if psf < lo: verdict = f"below the listed range, by about {round((lo - psf) / lo * 100)}%"
            elif psf > hi: verdict = f"above the top of the listed range, by about {round((psf - hi) / hi * 100)}%"
            else: verdict = f"inside the listed range ({round((psf - lo) / (hi - lo) * 100)}% of the way from low to high)"
            lines.append(f"- {r.locality}: unverified list range {inr(lo)} to {inr(hi)}{'+' if r.open_ended else ''} per sq ft, so this is {verdict}.")
        lines.append(f"If the quoted area is saleable (super built-up) and not RERA carpet area, the carpet rate would be about "
                     f"{inr(round(psf * LOADING[0]))} to {inr(round(psf * LOADING[1]))} per sq ft (loading {LOADING[0]} to {LOADING[1]} times). "
                     f"Ask which basis the quote uses before comparing.")
    else:
        lines.append("No area from the rate list was named, so there is nothing to compare with. Ask which locality it is.")
    lines.append(f"On a resale flat there is often room to negotiate {RESALE_DISCOUNT[0]}% to {RESALE_DISCOUNT[1]}% below asking, "
                 f"which here would be about {money(price * (1 - RESALE_DISCOUNT[1] / 100))} to {money(price * (1 - RESALE_DISCOUNT[0] / 100))}. "
                 "This is a rule of thumb, not a guarantee. Compare with recent registered sales on the IGR Index II records before agreeing.")
    return Chunk(id="calc#3", doc_id="calc", title="Cost calculation (computed by code)", section="Fair price check",
                 text="\n".join(lines), source="costs.py", description="Price per sq ft compared with the area range, in code")


def _buy_vs_rent_chunk(price: float, years: int, text: str, rates: Rates | None) -> Chunk:
    """Cash comparison of buying a ready flat with a loan versus renting an equal flat for `years`."""
    other = bool(_looks_like_other_mmr(text, rates))
    f = forward(price, other, ready=True)
    loan, e, ltv = f["loan"], f["emi"], f["ltv"]
    n, k, r = YEARS * 12, min(years, YEARS) * 12, INTEREST / 1200
    balance = loan * ((1 + r) ** n - (1 + r) ** k) / ((1 + r) ** n - 1)
    one_time = f["stamp_amt"] + f["reg"] + price * 0.015            # stamp, registration, 1.5% brokerage
    down = price - loan
    cash_buy = down + one_time + e * k
    rent_month = price * DEFAULT_YIELD / 100 / 12
    cash_rent = rent_month * 12 * years
    p_end = (cash_buy - cash_rent) + balance + price * SELL_COST / 100   # sale price that makes buying break even
    growth = (p_end / price - 1) * 100
    per_year = ((p_end / price) ** (1 / years) - 1) * 100
    lines = [f"Buy-versus-rent check done by code, not by the language model. Flat price {money(price)}, stay {years} years, ready flat, "
             f"loan {ltv}% of price ({money(loan)}) at {INTEREST}% for {YEARS} years, EMI about {inr(round(e))} rupees a month.",
             f"Buying: down payment {money(down)} plus one-time costs about {money(one_time)} (stamp duty, registration, brokerage) plus "
             f"EMIs of {money(e * k)} over {years} years. Cash out about {money(cash_buy)}. Loan still owed after {years} years about {money(balance)}.",
             f"Renting an equal flat: rent about {inr(round(rent_month))} rupees a month, assuming a {DEFAULT_YIELD}% gross rental yield "
             f"(an unverified guess; real rent in the area may differ) and no yearly rent rise. Cash out about {money(cash_rent)}.",
             f"Break-even: after {years} years the flat must sell for about {money(p_end)} (a rise of about {growth:.0f}%, or {per_year:.1f}% a year) "
             f"for buying to match renting in cash, after repaying the loan and {SELL_COST:g}% selling brokerage. This ignores what the "
             f"down payment could earn if invested, tax benefits on the loan, and rent rises, so it is only a rough guide.",
             "Short stays (under about 5 years) usually favour renting because of the one-time costs. No future price rise or rent is guaranteed."]
    return Chunk(id="calc#4", doc_id="calc", title="Cost calculation (computed by code)", section="Buy versus rent",
                 text="\n".join(lines), source="costs.py", description="Buy versus rent cash comparison, in code")
