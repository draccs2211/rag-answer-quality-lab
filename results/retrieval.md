## Retrieval, main questions (44 answerable questions)

| Chunking + method | hit@1 | hit@3 | hit@5 | evidence@5 | mrr@10 |
|---|---|---|---|---|---|
| fixed + bm25 | 0.23 | 0.34 | 0.52 | 0.36 | 0.34 |
| fixed + bm25 + rewrite | 0.25 | 0.41 | 0.64 | 0.45 | 0.40 |
| fixed + dense | 0.48 | 0.75 | 0.82 | 0.68 | 0.62 |
| fixed + dense + rewrite | 0.43 | 0.75 | 0.84 | 0.73 | 0.60 |
| fixed + hybrid | 0.36 | 0.61 | 0.70 | 0.55 | 0.50 |
| fixed + hybrid + rewrite | 0.36 | 0.66 | 0.82 | 0.68 | 0.53 |
| section + bm25 | 0.34 | 0.57 | 0.59 | 0.55 | 0.45 |
| section + bm25 + rewrite | 0.45 | 0.73 | 0.77 | 0.68 | 0.61 |
| section + dense | 0.64 | 0.77 | 0.77 | 0.68 | 0.71 |
| section + dense + rewrite | 0.68 | 0.82 | 0.89 | 0.77 | 0.77 |
| section + hybrid | 0.57 | 0.68 | 0.68 | 0.61 | 0.64 |
| section + hybrid + rewrite | 0.64 | 0.84 | 0.93 | 0.86 | 0.76 |
| section + bm25 -> whole sections | 0.34 | 0.57 | 0.59 | 0.55 | 0.46 |
| section + bm25 + rewrite -> whole sections | 0.45 | 0.73 | 0.80 | 0.75 | 0.61 |
| section + dense -> whole sections | 0.64 | 0.80 | 0.82 | 0.73 | 0.72 |
| section + dense + rewrite -> whole sections | 0.68 | 0.84 | 0.93 | 0.93 | 0.78 |
| section + hybrid -> whole sections | 0.57 | 0.68 | 0.68 | 0.64 | 0.65 |
| section + hybrid + rewrite -> whole sections | 0.64 | 0.86 | 0.95 | 0.93 | 0.76 |
| version 2: planned searches -> whole sections | 0.80 | 0.98 | 0.98 | 0.98 | 0.88 |

### hit@5 by question type

| Chunking + method | direct (n=12) | paraphrase (n=14) | confusable (n=8) | multi (n=6) | hindi_hinglish (n=4) |
|---|---|---|---|---|---|
| fixed + bm25 | 0.67 | 0.29 | 0.88 | 0.67 | 0.00 |
| fixed + bm25 + rewrite | 0.67 | 0.43 | 0.75 | 0.83 | 0.75 |
| fixed + dense | 0.92 | 0.86 | 0.88 | 1.00 | 0.00 |
| fixed + dense + rewrite | 0.92 | 0.71 | 0.88 | 1.00 | 0.75 |
| fixed + hybrid | 0.92 | 0.50 | 0.88 | 0.83 | 0.25 |
| fixed + hybrid + rewrite | 0.92 | 0.64 | 1.00 | 0.83 | 0.75 |
| section + bm25 | 1.00 | 0.29 | 0.88 | 0.50 | 0.00 |
| section + bm25 + rewrite | 1.00 | 0.50 | 0.88 | 1.00 | 0.50 |
| section + dense | 0.83 | 0.71 | 1.00 | 1.00 | 0.00 |
| section + dense + rewrite | 0.83 | 0.93 | 1.00 | 1.00 | 0.50 |
| section + hybrid | 1.00 | 0.36 | 1.00 | 0.83 | 0.00 |
| section + hybrid + rewrite | 1.00 | 0.86 | 1.00 | 1.00 | 0.75 |
| section + bm25 -> whole sections | 1.00 | 0.29 | 0.88 | 0.50 | 0.00 |
| section + bm25 + rewrite -> whole sections | 1.00 | 0.57 | 0.88 | 1.00 | 0.50 |
| section + dense -> whole sections | 0.92 | 0.79 | 1.00 | 1.00 | 0.00 |
| section + dense + rewrite -> whole sections | 0.92 | 0.93 | 1.00 | 1.00 | 0.75 |
| section + hybrid -> whole sections | 1.00 | 0.36 | 1.00 | 0.83 | 0.00 |
| section + hybrid + rewrite -> whole sections | 1.00 | 0.86 | 1.00 | 1.00 | 1.00 |
| version 2: planned searches -> whole sections | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 |

hit@k: a chunk of a gold section is in the top k. evidence@5: the top 5 contain every gold quote.
