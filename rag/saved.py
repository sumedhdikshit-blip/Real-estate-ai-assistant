"""Saved answers for the example questions on the page.

The free AI plan is shared by every visitor, so when many people click the example chips at once, some
would get raw passages instead of a written answer. These answers were written by the real pipeline
(`python -m eval.make_saved`) and are served instantly. They are only used while the "fingerprint" matches:
if the knowledge files, the rate table, the calculator or the prompt change, the saved answers switch
themselves off and the normal pipeline runs again, so a stale answer can never be shown.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import ingest

ROOT = Path(__file__).resolve().parent.parent
SAVED_FILE = ROOT / "data" / "saved_answers.json"
_CODE_FILES = [ROOT / "rag" / "chunking.py", ROOT / "rag" / "ingest.py", ROOT / "rag" / "costs.py", ROOT / "rag" / "llm.py", ROOT / "rag" / "assistant.py", ROOT / "rag" / "rates.py",
               ROOT / "data" / "mumbai_rates.csv", ROOT / "rag" / "area_price.py", ROOT / "rag" / "money_guard.py"]


def normalise(question: str) -> str:
    return " ".join(question.lower().split())


def fingerprint() -> str:
    """One value for everything an answer depends on. Line endings are ignored so Windows and Linux agree."""
    h = hashlib.sha256()
    for path in list(ingest.knowledge_files()) + _CODE_FILES:
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def load(path: Path = SAVED_FILE) -> dict[str, dict]:
    """The saved answers, or {} if the file is missing or out of date."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if data.get("fingerprint") != fingerprint():
        return {}
    return data.get("answers", {})
