# Retrieval evaluation

92 chunks from 14 documents, model `sentence-transformers/all-MiniLM-L6-v2`, vector backend `faiss`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 86% | 96% | 0.91 |
| Vector only | 71% | 88% | 0.78 |
| Hybrid (RRF) | 82% | 96% | 0.88 |

51 on-topic questions. A hit means a chunk from a correct document was retrieved.

## Refusing off-topic questions

- On-topic questions answered: 100% (51 questions)
- Off-topic questions refused: 88% (8 questions)
- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.

## Questions that missed (hybrid)

- What happens if I buy at a price lower than the government's minimum rate?
- Can the builder change the approved plan after I book?
