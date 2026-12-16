# RAG Answer Quality Lab: Indian Acts

Question answering over 26 Indian Acts, with an evaluation harness that measures whether the right
section was retrieved (hit-rate) and whether the answer is supported by it (faithfulness).

**Not legal advice.** The text is a 2020-21 snapshot. Some of these Acts have since been amended,
struck down in part, or replaced.

## Results

What failed and why, in one page: **[WRITEUP.md](WRITEUP.md)**

### Fresh questions

13 questions added after the fixes, and committed before the system was run on them: 9 answerable, 4 not.
Scores are lower than on the development questions below, and are the fairer estimate.

| Metric | Baseline | With rewriting |
|---|---|---|
| Exact evidence in the top 5 sections | 7/9 (78%) | 8/9 (89%) |
| Correct against the reference | 3/9 (33%) | 6/9 (67%) |
| Faithfulness: claims supported by the sources | 18/19 (95%) | 33/38 (87%) |
| Faithfulness: answers with every claim supported | 6/7 (86%) | 6/10 (60%) |
| Unanswerable questions correctly refused | 4/4 | 3/4 |

### Development questions: retrieval hit-rate

44 answerable questions. *hit@k*: the correct section *of the correct Act* is in the top k.
*evidence@5*: the top 5 contain the exact supporting quotes, which is stricter. *rewrite*: the question is
first rewritten into legal English by `gpt-4o-mini`. *whole sections*: search small chunks, return the
full sections they came from.

| Setup | hit@1 | hit@3 | hit@5 | evidence@5 | mrr@10 |
|---|---|---|---|---|---|
| fixed + bm25 | 0.23 | 0.34 | 0.52 | 0.36 | 0.34 |
| fixed + dense | 0.48 | 0.75 | 0.82 | 0.68 | 0.62 |
| fixed + hybrid | 0.36 | 0.61 | 0.70 | 0.55 | 0.50 |
| section + bm25 | 0.34 | 0.57 | 0.59 | 0.55 | 0.45 |
| section + dense | 0.64 | 0.77 | 0.77 | 0.68 | 0.71 |
| section + hybrid | 0.57 | 0.68 | 0.68 | 0.61 | 0.64 |
| section + dense -> whole sections (default) | 0.64 | 0.80 | 0.82 | 0.73 | 0.72 |
| section + dense + rewrite -> whole sections | **0.68** | 0.84 | 0.93 | **0.93** | **0.78** |
| section + hybrid + rewrite -> whole sections | 0.64 | **0.86** | **0.95** | **0.93** | 0.76 |

All 18 setups, and a breakdown by question type: [results/retrieval.md](results/retrieval.md)

### Development questions: answer quality

All 52 questions, dense retrieval, top 5 whole sections. "Before" is the version before the three fixes
described in the write-up.

| Metric | Before | After | Before + rewrite | After + rewrite |
|---|---|---|---|---|
| Faithfulness: claims supported by the sources | 69/72 (96%) | 67/70 (96%) | 85/88 (97%) | 71/75 (95%) |
| Faithfulness: answers with every claim supported | 31/34 (91%) | 33/36 (92%) | 38/40 (95%) | 37/41 (90%) |
| Correct against the reference | 28/44 (64%) | 27/44 (61%) | 32/44 (73%) | **36/44 (82%)** |
| Unanswerable questions correctly refused | 8/8 | 8/8 | 8/8 | 8/8 |
| English questions answered in Hindi or Hinglish* | 19/34 | 8/35 | 23/37 | 8/37 |

Faithfulness covers only the questions the system answered.
\* Counted by reading the answers. The automatic check only sees Hindi *script*, so it reports 0 after the fix.

Every answer, its claims and its verdicts are in [results/](results/), with the earlier run in
[results/before_fixes/](results/before_fixes/).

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
python -m eval.run_retrieval           # add --set heldout for the fresh questions
python -m eval.run_answers --rescore     # rebuild the answer tables from the saved answers
python -m raglab.answer --retrieve-only "Can I appeal a Lok Adalat award?"
```

Uses the OpenAI API. Copy `.env.example` to `.env` and add your key first:

```
python -m raglab.answer "Can I appeal a Lok Adalat award?"
python -m eval.check_judge             # is the faithfulness judge itself reliable?
python -m eval.run_answers             # faithfulness, correctness, refusals
python -m eval.run_answers --rewrite   # same, with query rewriting (best results)
python -m eval.run_answers --set heldout --rewrite   # fresh questions
```

## How it works

1. **Corpus** (`raglab/build_corpus.py`): national text of 26 Acts, 1,865 sections, one JSON file per Act.
2. **Chunking** (`raglab/chunking.py`): fixed 1,000-character windows, or one chunk per section with
   the Act title and heading attached.
3. **Retrieval** (`raglab/retrieval.py`): BM25, dense (`bge-small-en-v1.5`, runs locally), or both
   combined with reciprocal rank fusion.
4. **Rewriting** (`raglab/rewrite.py`, optional): turns the question into legal English before searching.
   Rewrites are cached and committed.
5. **Answering** (`raglab/answer.py`): `gpt-4o-mini` reads the 5 best whole sections, and must cite them
   or say that they do not contain the answer.
6. **Evaluation** (`eval/`):
   - *Faithfulness*: a judge splits each answer into claims and checks each one against the sources only.
   - *Correctness*: a separate judge compares the answer with a reference answer.
   - *Judge check*: 15 correct answers and 15 deliberately corrupted ones test the faithfulness judge.

## The questions

**Development set:** 52 questions in `eval/questions.jsonl`: 12 direct, 14 in everyday language, 8 where another Act or
section has a near-identical rule, 6 needing two sections, 4 in Hindi or Hinglish, and 8 that the
corpus cannot answer. They were written before any retrieval result was seen, but the
fixes were designed after seeing failures on them.

**Fresh set:** 13 questions in `eval/heldout.jsonl`, supplied by the project author after the fixes.

Every answerable question has a quote that a test checks word for word against the cited section.

## AI tools used

- **Claude Code (Claude Opus 5.5)** wrote the code, the tests, the 52 development questions, all
  reference answers, and the first drafts of this README and the write-up. It also did the manual
  review of the answers that the write-up describes.
- **gpt-4o-mini** rewrites questions, writes the answers and judges them when the evaluation runs.

## Data source

Act text: S. Parashar, *An annotated dataset of Central Acts enacted by the Indian Parliament for legal
research*, [doi:10.5281/zenodo.5088102](https://doi.org/10.5281/zenodo.5088102), CC BY 4.0. Changes made:
26 Acts selected, flattened to sections, footnote markers removed, and
state amendments moved to a separate field that is not searched.
