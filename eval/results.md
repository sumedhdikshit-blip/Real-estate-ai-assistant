# Retrieval evaluation

81 chunks from 12 documents, model `sentence-transformers/all-MiniLM-L6-v2`, vector backend `faiss`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 76% | 93% | 0.83 |
| Vector only | 68% | 88% | 0.76 |
| Hybrid (RRF) | 73% | 93% | 0.82 |

41 on-topic questions. A hit means a chunk from a correct document was retrieved.

## Refusing off-topic questions

- On-topic questions answered: 100% (41 questions)
- Off-topic questions refused: 88% (8 questions)
- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.

## Questions that missed (hybrid)

- How can I verify that a project is registered before booking?
- What percentage of the flat price will the bank finance?
- Can the builder change the approved plan after I book?
