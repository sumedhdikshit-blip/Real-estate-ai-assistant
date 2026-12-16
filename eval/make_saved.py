"""Write data/saved_answers.json: real answers (from the live pipeline) to the example questions.

Needs a Groq key. Run again after changing knowledge, rates, the calculator or the prompt:
    python -m eval.make_saved
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from api import build_assistant  # noqa: E402
from rag import saved  # noqa: E402

EXTRA = [
    "EMI on 50 lakh loan at 9% for 15 years",
    "Should I rent or buy a 1.2 Cr flat in Thane if I stay 4 years?",
    "My builder is 2 years late, what can I do?",
]


def example_questions() -> list[str]:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    return re.findall(r'data-q="([^"]+)"', html) + EXTRA


def main() -> None:
    assistant = build_assistant()
    if assistant.llm is None:
        raise SystemExit("No GROQ_API_KEY, so these would not be written answers.")
    assistant.saved = {}
    answers = {}
    for q in example_questions():
        for attempt in range(4):
            assistant._cache.clear()
            result = assistant.answer(q)
            if result["mode"] == "llm" and not result["answer"].lower().startswith("i don't have that information"):
                answers[saved.normalise(q)] = result
                print(f"saved  {q[:60]}")
                break
            print(f"retry  {q[:60]} ({result['mode']})")
            time.sleep(20)
        else:
            raise SystemExit(f"Could not get a written answer for: {q}")
        time.sleep(3)
    out = {"fingerprint": saved.fingerprint(), "answers": answers}
    saved.SAVED_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(answers)} answers to {saved.SAVED_FILE}")


if __name__ == "__main__":
    main()
