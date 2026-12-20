from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
INDEX_DIR = ROOT / "data" / "index"
RESULTS_DIR = ROOT / "results"
QUESTION_FILES = {
    "main": ROOT / "eval" / "questions.jsonl",
    # Added after the fixes, and committed before the system was run on them.
    "heldout": ROOT / "eval" / "heldout.jsonl",
}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
ANSWER_MODEL = "gpt-4o-mini"
GATE_MODEL = "gpt-4.1-mini"  # caught a misapplied Act that gpt-4o-mini let through
JUDGE_MODEL = "gpt-4.1-mini"  # not the answering model, so it does not mark its own work
BUDGET_USD = 0.38  # hard limit on total OpenAI spending, enforced in raglab/llm.py
TOP_K = 5
PLAN_TOP_K = 6  # sections given to the model in version 2 (raglab/pipeline.py)
# Dense beat hybrid in eval/run_retrieval.py; see results/retrieval.md.
CHUNKING = "section"
METHOD = "dense"
