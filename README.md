# RAG Answer Quality Lab: Indian Acts

Question answering over 26 Indian Acts, with an evaluation harness that measures whether the right
section was retrieved (hit-rate) and whether the answer is supported by it (faithfulness).

**Not legal advice.** The text is a 2020-21 snapshot. Some of these Acts have since been amended,
struck down in part, or replaced.

## Results

What failed and why, in one page: **[WRITEUP.md](WRITEUP.md)**

### Answer quality

Version 1 searches once and answers. Version 2 plans its searches, checks that the law applies, and can be
stopped by a second model. `gpt-4o-mini` writes the answers in all three setups.

| Metric | Version 1 | Version 1 + rewriting | Version 2 |
|---|---|---|---|
| **Development set:** correct against the reference | 28/44 (64%) | 36/44 (82%) | **41/44 (93%)** |
| Faithfulness: claims supported by the sources* | 67/70 (96%) | 71/75 (95%) | 85/85 (100%) |
| Faithfulness: answers with every claim supported* | 33/36 (92%) | 37/41 (90%) | 44/44 (100%) |
| Unanswerable questions correctly refused | 8/8 | 8/8 | 7/8 |
| **Later set:** correct against the reference | 2/9 (22%) | 6/9 (67%) | **8/9 (89%)** |
| Faithfulness: claims supported by the sources* | 18/19 (95%) | 33/38 (87%) | 29/29 (100%) |
| Faithfulness: answers with every claim supported* | 6/7 (86%) | 6/10 (60%) | 9/9 (100%) |
| Unanswerable questions correctly refused | 4/4 | 3/4 | 4/4 |

How to read this table:

- **The version 2 scores are optimistic.** The later set was new to version 1, but version 2 was designed after
  seeing failures on it. Version 2 has not been tested on unseen questions.
- **\* Do not compare faithfulness across versions.** Version 1 was judged by `gpt-4o-mini`, version 2 by
  `gpt-4.1-mini` with a stricter prompt. Correctness was judged by `gpt-4.1-mini` everywhere.
- **The 100% is not believable.** The faithfulness judge catches only about half of real errors (next table).
  Reading every answer by hand found two wrong ones that it passed, D04 and D08, and one that the correctness
  judge marked too strictly, D07. That makes 40/44.
- The one missed refusal (U04) says that the sources do not give the fee, but it is not flagged as a refusal.

### Is the judge reliable?

Faithful and unfaithful answers with known labels, and how many each judge got right:

| Judge | Planted: faithful | Planted: unfaithful | Real: faithful | Real: unfaithful |
|---|---|---|---|---|
| `gpt-4o-mini`, version 1 prompt | 15/15 | 15/15 | not run | not run |
| `gpt-4o-mini`, stricter prompt | not run | not run | 8/8 | 3/8 |
| `gpt-4.1-mini`, stricter prompt (used for version 2) | not run | not run | 8/8 | 4/8 |

*Planted* errors were written on purpose. *Real* ones are answers that this system gave.

### Retrieval hit-rate

44 answerable development questions. *hit@k*: the correct section *of the correct Act* is in the top k.
*evidence@5*: the top 5 contain the exact supporting quotes, which is stricter. *rewrite*: the question is
first rewritten into legal English. *whole sections*: search small chunks, return the full sections.

| Setup | hit@1 | hit@3 | hit@5 | evidence@5 | mrr@10 |
|---|---|---|---|---|---|
| fixed + bm25 | 0.23 | 0.34 | 0.52 | 0.36 | 0.34 |
| fixed + dense | 0.48 | 0.75 | 0.82 | 0.68 | 0.62 |
| fixed + hybrid | 0.36 | 0.61 | 0.70 | 0.55 | 0.50 |
| section + bm25 | 0.34 | 0.57 | 0.59 | 0.55 | 0.45 |
| section + dense | 0.64 | 0.77 | 0.77 | 0.68 | 0.71 |
| section + hybrid | 0.57 | 0.68 | 0.68 | 0.61 | 0.64 |
| version 1: section + dense -> whole sections | 0.64 | 0.80 | 0.82 | 0.73 | 0.72 |
| version 1 + rewrite | 0.68 | 0.84 | 0.93 | 0.93 | 0.78 |
| **version 2: planned searches -> whole sections** | **0.80** | **0.98** | **0.98** | **0.98** | **0.88** |

All setups, by question type: [development set](results/retrieval.md), [later set](results/heldout_retrieval.md).
Every answer, claim and verdict is in [results/](results/). [results/before_fixes/](results/before_fixes/) holds
the first run of version 1, marked by the old judge.

## Run it

Needs Python 3.10+. The corpus and the embedding vectors are committed, so nothing has to be rebuilt.

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Free, no API key (the first run downloads a small embedding model):

```
pytest
python -m eval.run_retrieval             # add --set heldout for the later set
python -m eval.run_answers --rescore     # rebuild the answer tables from the saved answers
python -m raglab.ask --retrieve-only "Can I appeal a Lok Adalat award?"
```

Uses the OpenAI API. Copy `.env.example` to `.env` and add your key first:

```
python -m raglab.ask "Can I appeal a Lok Adalat award?"
python -m eval.run_answers                   # version 2: faithfulness, correctness, refusals
python -m eval.run_answers --set heldout     # the later set
python -m eval.run_answers --mode rewrite    # version 1 with rewriting; or --mode baseline
python -m eval.check_judge --real            # how many real errors does the judge catch?
```

**Spending is capped.** Every call goes through `raglab/llm.py`, which stops before the total could pass
`BUDGET_USD` (0.38 US dollars, set in `raglab/config.py`) and never pays twice for an identical call.
Building and testing version 2 cost about $0.31.

## How it works

1. **Corpus** (`raglab/build_corpus.py`): national text of 26 Acts, 1,865 sections, one JSON file per Act.
2. **Chunking** (`raglab/chunking.py`): fixed 1,000-character windows, or one chunk per section with
   the Act title and heading attached.
3. **Plan** (`raglab/pipeline.py`): `gpt-4o-mini` names the language and writes up to three searches in legal
   English, each with the Act that probably applies. Plans are cached and committed.
4. **Retrieve** (`raglab/retrieval.py`): each search uses BM25 and dense vectors (`bge-small-en-v1.5`, runs
   locally), combined with reciprocal rank fusion. The searches take turns to fill six places, so that each part of
   a question gets its section. The question as written is also searched, in case the planner chose the wrong Act.
5. **Answer**: `gpt-4o-mini` reads the six whole sections, notes whether each Act covers the user's situation,
   then answers with citations or refuses.
6. **Gate**: `gpt-4.1-mini` sees only the cited sections and can stop the answer, for example when a rule about
   builders is applied to a landlord. It cannot rewrite the answer.
7. **Evaluation** (`eval/`):
   - *Faithfulness*: a judge splits each answer into claims and checks each one against the sources only.
   - *Correctness*: a separate judge compares the answer with a reference answer.
   - *Judge check*: answers with known labels test the faithfulness judge.

Version 1 is kept in `raglab/answer.py` and `raglab/rewrite.py` so that the comparison can be repeated.

## The questions

**Development set:** 52 questions in `eval/questions.jsonl`: 12 direct, 14 in everyday language, 8 where another Act or
section has a near-identical rule, 6 needing two sections, 4 in Hindi or Hinglish, and 8 that the
corpus cannot answer. They were written before any retrieval result was seen, but the
fixes were designed after seeing failures on them.

**Later set:** 13 questions in `eval/heldout.jsonl`, supplied by the project author and committed before
version 1 was run on them. Version 2 was designed after that run, so they are no longer unseen.

Every answerable question has a quote that a test checks word for word against the cited section.

## AI tools used

- **Claude Code (Claude Opus 5.5)** wrote the code, the tests, the 52 development questions, all
  reference answers, and the first drafts of this README and the write-up. It also did the manual
  review of the answers that the write-up describes.
- **gpt-4o-mini** plans and answers questions when the system runs. **gpt-4.1-mini** is the gate and the judge.

## Data source

Act text: S. Parashar, *An annotated dataset of Central Acts enacted by the Indian Parliament for legal
research*, [doi:10.5281/zenodo.5088102](https://doi.org/10.5281/zenodo.5088102), CC BY 4.0. Changes made:
26 Acts selected, flattened to sections, footnote markers removed, and
state amendments moved to a separate field that is not searched.
