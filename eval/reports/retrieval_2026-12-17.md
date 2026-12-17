# Retrieval eval — 2026-12-17

50 questions (`eval/questions.jsonl`) over 13,247 chunks from 20 filings; dense embedder `lsa`. A hit is a top-6 chunk from the right company that contains one of the question's gold evidence phrases.

| System | Recall@1 | Recall@3 | Recall@6 | MRR@6 | nDCG@6 | ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.420 | 0.760 | 0.820 | 0.580 | 0.453 | 5 |
| dense | 0.420 | 0.680 | 0.760 | 0.550 | 0.413 | 1 |
| hybrid | 0.460 | 0.760 | 0.860 | 0.606 | 0.464 | 7 |
| hybrid+rerank | 0.600 | 0.760 | 0.920 | 0.702 | 0.563 | 872 |

## Recall@6 by question kind

| Kind | n | bm25 | dense | hybrid | hybrid+rerank |
|---|---|---|---|---|---|
| fact | 7 | 0.86 | 0.86 | 1.00 | 0.86 |
| number | 31 | 0.84 | 0.68 | 0.81 | 0.94 |
| table | 10 | 0.70 | 0.90 | 0.90 | 0.90 |
| unnamed | 2 | 1.00 | 1.00 | 1.00 | 1.00 |

## Misses at 6

- **bm25**: q02, q13, q14, q16, q26, q27, q32, q44, q45
- **dense**: q07, q08, q13, q25, q29, q31, q33, q34, q38, q39, q40, q44
- **hybrid**: q13, q25, q29, q33, q34, q44, q45
- **hybrid+rerank**: q14, q16, q34, q44
