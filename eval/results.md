# Retrieval evaluation

92 chunks from 14 documents, model `sentence-transformers/all-MiniLM-L6-v2`, vector backend `faiss`.

| Method | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword only (BM25) | 82% | 92% | 0.87 |
| Vector only | 69% | 84% | 0.75 |
| Hybrid (RRF) | 80% | 90% | 0.85 |

51 on-topic questions. A hit means a chunk from a correct document was retrieved.

## Refusing off-topic questions

- On-topic questions answered: 100% (51 questions)
- Off-topic questions refused: 88% (8 questions)
- The refusal rule was tuned on this same small set, so treat these two numbers as optimistic.

## Questions that missed (hybrid)

- Is a builder allowed to use the money I pay for some other project?
- How can I verify that a project is registered before booking?
- What happens if I buy at a price lower than the government's minimum rate?
- What percentage of the flat price will the bank finance?
- Can the builder change the approved plan after I book?
