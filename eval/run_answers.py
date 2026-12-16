"""End-to-end check of the real answers (retrieval + calculator + the Groq model).

Needs GROQ_API_KEY. Each question lists words the answer must contain ("all"), words of which at
least one must appear ("any"), words that must not appear ("none"), or "refuse": true when the
assistant should decline. This is a smoke test with keyword checks, not a measure of answer quality.
Run: python -m eval.run_answers
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from api import build_assistant  # noqa: E402

REFUSALS = ("i don't have that information", "i couldn't find this in my knowledge base")


def check(case: dict, answer: str, mode: str) -> list[str]:
    low, problems = answer.lower().replace("\u202f", " ").replace("\u00a0", " ").replace(" %", "%"), []
    if case.get("refuse") and not (mode == "out_of_scope" or any(r in low for r in REFUSALS)):
        problems.append("should have refused")
    if not case.get("refuse") and any(r in low for r in REFUSALS):
        problems.append("refused a question it should answer")
    for w in case.get("all", []):
        if w.lower() not in low:
            problems.append(f"missing '{w}'")
    if case.get("any") and not any(w.lower() in low for w in case["any"]):
        problems.append(f"none of {case['any']} found")
    for w in case.get("none", []):
        if w.lower() in low:
            problems.append(f"contains forbidden '{w}'")
    return problems


def main() -> int:
    assistant = build_assistant()
    if assistant.llm is None:
        print("No GROQ_API_KEY: this evaluation needs the real model.")
        return 1
    cases = [json.loads(l) for l in (ROOT / "eval" / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, passed = [], 0
    for case in cases:
        result = assistant.answer(case["q"])
        problems = check(case, result["answer"], result["mode"])
        passed += not problems
        rows.append(f"| {'PASS' if not problems else 'FAIL'} | {case['q']} | {'; '.join(problems) or '-'} |")
        print(rows[-1])
    report = (f"# End-to-end answer check\n\nModel `{assistant.llm.name}`. {passed} of {len(cases)} questions passed the keyword checks.\n\n"
              "| Result | Question | Problems |\n|---|---|---|\n" + "\n".join(rows) +
              "\n\nKeyword checks only: a pass does not prove the answer is good, and the model can vary between runs.\n")
    (ROOT / "eval" / "answers_results.md").write_text(report, encoding="utf-8")
    print(f"\n{passed}/{len(cases)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
