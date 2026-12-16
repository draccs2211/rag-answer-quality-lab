## Retrieval (44 answerable questions)

| Chunking + method | hit@1 | hit@3 | hit@5 | evidence@5 | mrr@10 |
|---|---|---|---|---|---|
| fixed + bm25 | 0.20 | 0.34 | 0.50 | 0.36 | 0.32 |
| fixed + bm25 + rewrite | 0.25 | 0.39 | 0.64 | 0.45 | 0.40 |
| fixed + dense | 0.48 | 0.73 | 0.80 | 0.66 | 0.62 |
| fixed + dense + rewrite | 0.43 | 0.75 | 0.84 | 0.73 | 0.61 |
| fixed + hybrid | 0.34 | 0.61 | 0.73 | 0.57 | 0.49 |
| fixed + hybrid + rewrite | 0.32 | 0.68 | 0.86 | 0.73 | 0.52 |
| section + bm25 | 0.34 | 0.57 | 0.59 | 0.55 | 0.45 |
| section + bm25 + rewrite | 0.45 | 0.73 | 0.77 | 0.68 | 0.61 |
| section + dense | 0.64 | 0.77 | 0.77 | 0.68 | 0.71 |
| section + dense + rewrite | 0.68 | 0.82 | 0.89 | 0.77 | 0.77 |
| section + hybrid | 0.57 | 0.68 | 0.68 | 0.61 | 0.64 |
| section + hybrid + rewrite | 0.64 | 0.84 | 0.93 | 0.86 | 0.76 |

### hit@5 by question type

| Chunking + method | direct (n=12) | paraphrase (n=14) | confusable (n=8) | multi (n=6) | hindi_hinglish (n=4) |
|---|---|---|---|---|---|
| fixed + bm25 | 0.67 | 0.29 | 0.88 | 0.50 | 0.00 |
| fixed + bm25 + rewrite | 0.67 | 0.43 | 0.75 | 0.83 | 0.75 |
| fixed + dense | 0.92 | 0.79 | 0.88 | 1.00 | 0.00 |
| fixed + dense + rewrite | 0.92 | 0.71 | 0.88 | 1.00 | 0.75 |
| fixed + hybrid | 1.00 | 0.50 | 0.88 | 0.83 | 0.25 |
| fixed + hybrid + rewrite | 1.00 | 0.71 | 1.00 | 0.83 | 0.75 |
| section + bm25 | 1.00 | 0.29 | 0.88 | 0.50 | 0.00 |
| section + bm25 + rewrite | 1.00 | 0.50 | 0.88 | 1.00 | 0.50 |
| section + dense | 0.83 | 0.71 | 1.00 | 1.00 | 0.00 |
| section + dense + rewrite | 0.83 | 0.93 | 1.00 | 1.00 | 0.50 |
| section + hybrid | 1.00 | 0.36 | 1.00 | 0.83 | 0.00 |
| section + hybrid + rewrite | 1.00 | 0.86 | 1.00 | 1.00 | 0.75 |

hit@k: a chunk of a gold section is in the top k. evidence@5: the top 5 contain every gold quote.
