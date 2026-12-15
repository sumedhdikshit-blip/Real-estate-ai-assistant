"""Area rate lookup.

A table of rates is not a good fit for embeddings: "rate in Worli" needs the Worli row,
not the paragraph that is closest in meaning. So place names are matched exactly, and the
matching rows are handed to the model as extra numbered passages.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk

DATA = Path(__file__).resolve().parent.parent / "data" / "mumbai_rates.csv"
DOC_ID = "mumbai_rates"
TITLE = "Indicative Mumbai area rates (unverified list)"
DESCRIPTION = "Per sq ft ranges for 135 Mumbai-area localities. Source and date unknown, so rough guide only."
MAX_ROWS = 4

# "Thane East" must not answer a general question about Thane (the dated Thane snapshot does)
NO_BASE_ALIAS = {"thane"}


def inr(n: int) -> str:
    """Indian digit grouping: 120000 -> 1,20,000."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    groups.insert(0, head)
    return ",".join(groups) + "," + tail


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _aliases(locality: str) -> set[str]:
    """Names a person might type for this row, e.g. 'Tardeo / Haji Ali' -> tardeo, haji ali."""
    without_brackets = re.sub(r"\(.*?\)", " ", locality)
    names = {_norm(part) for part in without_brackets.split("/")}
    names.add(_norm(locality.replace("/", " ")))
    for n in list(names):
        for variant in (re.sub(r" (east|west)$", "", n), re.sub(r"( \d+)+$", "", n)):
            if variant != n and variant not in NO_BASE_ALIAS:
                names.add(variant)
    return {n for n in names if len(n) > 2}


@dataclass
class RateRow:
    id: int
    locality: str
    region: str
    low: int
    high: int
    open_ended: bool
    source: str
    as_of: str
    aliases: set[str]

    def to_chunk(self) -> Chunk:
        plus = "+" if self.open_ended else ""
        text = (f"{self.locality} ({self.region}): indicative range about {inr(self.low)} to "
                f"{inr(self.high)}{plus} rupees per sq ft. This comes from an unverified list: its "
                f"source and date are unknown. Use it only as a rough guide, not as a quote.")
        return Chunk(id=f"{DOC_ID}#{self.id}", doc_id=DOC_ID, title=TITLE, section=self.locality,
                     text=text, source="mumbai_rates.csv", description=DESCRIPTION)


class Rates:
    def __init__(self, rows: list[RateRow]):
        self.rows = rows

    @classmethod
    def load(cls, path: Path = DATA) -> "Rates":
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(RateRow(id=int(r["id"]), locality=r["locality"], region=r["region"],
                                    low=int(r["low"]), high=int(r["high"]),
                                    open_ended=r["open_ended"] == "1", source=r["source"],
                                    as_of=r["as_of"], aliases=_aliases(r["locality"])))
        return cls(rows)

    def find(self, text: str) -> list[RateRow]:
        """Rows whose place name appears in the text. 'Andheri West' beats plain 'Andheri'."""
        q = f" {_norm(text)} "
        spans = []  # (start, end, row)
        for row in self.rows:
            for alias in row.aliases:
                needle = f" {alias} "
                start = q.find(needle)
                while start != -1:
                    spans.append((start, start + len(needle), row))
                    start = q.find(needle, start + 1)
        spans.sort(key=lambda s: s[0] - s[1])  # longest first
        accepted: list[tuple[int, int, RateRow]] = []
        for s, e, row in spans:
            hidden = any(a_s <= s and e <= a_e and (a_e - a_s) > (e - s) and a_row is not row
                         for a_s, a_e, a_row in accepted)
            if not hidden:
                accepted.append((s, e, row))
        found = {row.id: row for _, _, row in accepted}
        return [found[i] for i in sorted(found)][:MAX_ROWS]

    def chunks_for(self, *texts: str) -> list[Chunk]:
        seen: dict[int, RateRow] = {}
        for t in texts:
            for row in self.find(t):
                seen.setdefault(row.id, row)
        return [seen[i].to_chunk() for i in sorted(seen)][:MAX_ROWS]
