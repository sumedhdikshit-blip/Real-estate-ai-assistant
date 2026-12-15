"""Measure retrieval quality on a small hand-written test set.

    python -m eval.run_eval

For every question we know which document should come back. We report:
  hit@1   the top chunk is from a correct document
  hit@4   a correct document is somewhere in the top 4 chunks (what the LLM sees)
  MRR     mean of 1 / rank of the first correct chunk (higher is better, max 1)
and how often off-topic questions are refused. Run it again after every change.
"""
from __future__ import annotations

import json
from pathlib import Path

from rag import ingest, store
from rag.embeddings import Embedder
from rag.retriever import Retriever

HERE = Path(__file__).resolve().parent
K = 4


def load_questions() -> list[dict]:
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evaluate(retriever: Retriever, questions: list[dict], mode: str) -> dict:
    on_topic = [q for q in questions if not q.get("off_topic")]
    hit1 = hitk = rr = 0.0
    misses = []
    for q in on_topic:
        hits = retriever.retrieve(q["q"], k=K, mode=mode).hits
        docs = [h.chunk.doc_id for h in hits]
        first = next((i for i, d in enumerate(docs) if d in q["docs"]), None)
        if first == 0:
            hit1 += 1
        if first is not None:
            hitk += 1
            rr += 1.0 / (first + 1)
        else:
            misses.append(q["q"])
    n = len(on_topic)
    return {"hit@1": hit1 / n, f"hit@{K}": hitk / n, "MRR": rr / n, "misses": misses, "n": n}


def scope_report(retriever: Retriever, questions: list[dict]) -> dict:
    """How often does the retriever decide a question is in scope (so the LLM is called)?"""
    on = [retriever.retrieve(q["q"], k=1).in_scope for q in questions if not q.get("off_topic")]
    off = [retriever.retrieve(q["q"], k=1).in_scope for q in questions if q.get("off_topic")]
    return {
        "answered_on_topic": sum(on) / len(on), "refused_off_topic": sum(not x for x in off) / len(off),
        "n_on": len(on), "n_off": len(off),
    }


def main() -> None:
    embedder = Embedder()
    if not ingest.index_is_fresh(model_name=embedder.name):
        ingest.build_index(embedder)
    chunks, vectors, meta = store.load(ingest.INDEX_DIR)
    retriever = Retriever(chunks, vectors, embedder)
    questions = load_questions()

    lines = [f"# Retrieval evaluation", "",
             f"{len(chunks)} chunks from {meta['documents']} documents, model `{meta['model']}`, "
             f"vector backend `{retriever.store.backend}`.", "",
             f"| Method | hit@1 | hit@{K} | MRR |", "|---|---|---|---|"]
    results = {}
    for mode, label in (("bm25", "Keyword only (BM25)"), ("vector", "Vector only"), ("hybrid", "Hybrid (RRF)")):
        r = evaluate(retriever, questions, mode)
        results[mode] = r
        lines.append(f"| {label} | {r['hit@1']:.0%} | {r[f'hit@{K}']:.0%} | {r['MRR']:.2f} |")
    n = results["hybrid"]["n"]
    lines += ["", f"{n} on-topic questions. A hit means a chunk from a correct document was retrieved.", ""]

    s = scope_report(retriever, questions)
    lines += ["## Refusing off-topic questions", "",
              f"- On-topic questions answered: {s['answered_on_topic']:.0%} ({s['n_on']} questions)",
              f"- Off-topic questions refused: {s['refused_off_topic']:.0%} ({s['n_off']} questions)",
              "- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.", ""]

    for mode in ("hybrid",):
        if results[mode]["misses"]:
            lines += [f"## Questions that missed ({mode})", ""] + [f"- {m}" for m in results[mode]["misses"]] + [""]

    report = "\n".join(lines)
    print(report)
    (HERE / "results.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
