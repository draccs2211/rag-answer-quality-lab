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
JUDGE_MODEL = "gpt-4o-mini"
TOP_K = 5
# Dense beat hybrid in eval/run_retrieval.py; see results/retrieval.md.
CHUNKING = "section"
METHOD = "dense"
