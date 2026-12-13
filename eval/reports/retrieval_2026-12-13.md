# Retrieval eval — 2026-12-13

50 questions (`eval/questions.jsonl`) over 13,247 chunks from 20 filings; dense embedder `lsa`. A hit is a top-6 chunk from the right company that contains one of the question's gold evidence phrases.

| System | Recall@1 | Recall@3 | Recall@6 | MRR@6 | nDCG@6 | ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.420 | 0.740 | 0.780 | 0.568 | 0.441 | 5 |
| dense | 0.420 | 0.640 | 0.800 | 0.551 | 0.404 | 1 |
| hybrid | 0.460 | 0.720 | 0.860 | 0.601 | 0.464 | 8 |
| hybrid+rerank | - | - | - | - | - | skipped: re-ranking needs the ml extra (pip install -e '.[ml]') |

## Recall@6 by question kind

| Kind | n | bm25 | dense | hybrid |
|---|---|---|---|---|
| fact | 7 | 0.86 | 1.00 | 1.00 |
| number | 31 | 0.77 | 0.71 | 0.81 |
| table | 10 | 0.70 | 0.90 | 0.90 |
| unnamed | 2 | 1.00 | 1.00 | 1.00 |

## Misses at 6

- **bm25**: q02, q08, q13, q14, q16, q26, q27, q32, q43, q44, q45
- **dense**: q07, q13, q25, q29, q31, q33, q34, q38, q40, q44
- **hybrid**: q13, q25, q29, q33, q34, q44, q45
