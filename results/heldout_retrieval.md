## Retrieval, heldout questions (9 answerable questions)

| Chunking + method | hit@1 | hit@3 | hit@5 | evidence@5 | mrr@10 |
|---|---|---|---|---|---|
| fixed + bm25 | 0.00 | 0.22 | 0.22 | 0.11 | 0.09 |
| fixed + bm25 + rewrite | 0.00 | 0.33 | 0.56 | 0.11 | 0.20 |
| fixed + dense | 0.11 | 0.33 | 0.44 | 0.11 | 0.30 |
| fixed + dense + rewrite | 0.22 | 0.56 | 0.67 | 0.33 | 0.45 |
| fixed + hybrid | 0.11 | 0.11 | 0.22 | 0.11 | 0.20 |
| fixed + hybrid + rewrite | 0.22 | 0.44 | 0.89 | 0.11 | 0.41 |
| section + bm25 | 0.11 | 0.44 | 0.44 | 0.11 | 0.22 |
| section + bm25 + rewrite | 0.33 | 0.78 | 0.89 | 0.56 | 0.52 |
| section + dense | 0.11 | 0.56 | 0.67 | 0.33 | 0.38 |
| section + dense + rewrite | 0.44 | 0.67 | 0.89 | 0.56 | 0.59 |
| section + hybrid | 0.33 | 0.44 | 0.56 | 0.22 | 0.45 |
| section + hybrid + rewrite | 0.56 | 0.89 | 0.89 | 0.33 | 0.73 |
| section + bm25 -> whole sections | 0.11 | 0.44 | 0.44 | 0.44 | 0.22 |
| section + bm25 + rewrite -> whole sections | 0.33 | 0.78 | 0.89 | 0.89 | 0.55 |
| section + dense -> whole sections | 0.11 | 0.67 | 0.78 | 0.78 | 0.40 |
| section + dense + rewrite -> whole sections | 0.44 | 0.67 | 1.00 | 0.89 | 0.59 |
| section + hybrid -> whole sections | 0.33 | 0.44 | 0.56 | 0.44 | 0.46 |
| section + hybrid + rewrite -> whole sections | 0.56 | 0.89 | 0.89 | 0.89 | 0.73 |
| version 2: planned searches -> whole sections | 0.56 | 0.78 | 1.00 | 0.89 | 0.70 |

### hit@5 by question type

| Chunking + method | paraphrase (n=2) | direct (n=2) | confusable (n=2) | multi (n=2) | hindi_hinglish (n=1) |
|---|---|---|---|---|---|
| fixed + bm25 | 0.00 | 0.00 | 0.50 | 0.50 | 0.00 |
| fixed + bm25 + rewrite | 0.50 | 0.50 | 0.50 | 0.50 | 1.00 |
| fixed + dense | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| fixed + dense + rewrite | 0.50 | 0.00 | 1.00 | 1.00 | 1.00 |
| fixed + hybrid | 0.00 | 0.50 | 0.00 | 0.50 | 0.00 |
| fixed + hybrid + rewrite | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| section + bm25 | 0.00 | 0.50 | 1.00 | 0.50 | 0.00 |
| section + bm25 + rewrite | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| section + dense | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| section + dense + rewrite | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| section + hybrid | 0.00 | 0.50 | 1.00 | 0.50 | 1.00 |
| section + hybrid + rewrite | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| section + bm25 -> whole sections | 0.00 | 0.50 | 1.00 | 0.50 | 0.00 |
| section + bm25 + rewrite -> whole sections | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| section + dense -> whole sections | 0.50 | 1.00 | 1.00 | 1.00 | 0.00 |
| section + dense + rewrite -> whole sections | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| section + hybrid -> whole sections | 0.00 | 0.50 | 1.00 | 0.50 | 1.00 |
| section + hybrid + rewrite -> whole sections | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| version 2: planned searches -> whole sections | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

hit@k: a chunk of a gold section is in the top k. evidence@5: the top 5 contain every gold quote.
