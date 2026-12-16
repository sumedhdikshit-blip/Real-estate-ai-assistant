# Retrieval evaluation

137 chunks from 20 documents, model `sentence-transformers/all-MiniLM-L6-v2`, vector backend `faiss`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 79% | 93% | 0.84 |
| Vector only | 66% | 89% | 0.76 |
| Hybrid (RRF) | 80% | 97% | 0.88 |

70 on-topic questions. A hit means a chunk from a correct document was retrieved.

## Refusing off-topic questions

- On-topic questions answered: 100% (70 questions)
- Off-topic questions refused: 88% (8 questions)
- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.

## Questions that missed (hybrid)

- What happens if I buy at a price lower than the government's minimum rate?
- Can the builder change the approved plan after I book?
