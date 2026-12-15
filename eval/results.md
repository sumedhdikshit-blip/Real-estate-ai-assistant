# Retrieval evaluation

81 chunks from 12 documents, model `sentence-transformers/all-MiniLM-L6-v2`, vector backend `faiss`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 81% | 94% | 0.86 |
| Vector only | 70% | 89% | 0.78 |
| Hybrid (RRF) | 81% | 94% | 0.87 |

47 on-topic questions. A hit means a chunk from a correct document was retrieved.

## Refusing off-topic questions

- On-topic questions answered: 100% (47 questions)
- Off-topic questions refused: 88% (8 questions)
- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.

## Questions that missed (hybrid)

- How can I verify that a project is registered before booking?
- What percentage of the flat price will the bank finance?
- Can the builder change the approved plan after I book?
