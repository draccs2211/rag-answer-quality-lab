"""Retrieval eval: 2 chunking strategies x 3 retrieval methods, and version 2. Free, no API key needed.

Setups with query rewriting (version 1) or planned searches (version 2) are added when every question has
a cached rewrite or plan, which `python -m eval.run_answers` creates.

    python -m eval.run_retrieval
    python -m eval.run_retrieval --set heldout
"""
import argparse
import json
from itertools import product

from raglab import pipeline
from raglab.chunking import Chunk
from raglab.config import QUESTION_FILES, RESULTS_DIR
from raglab.retrieval import Retriever
from raglab.rewrite import cache_key, load_cache

METHODS = ("bm25", "dense", "hybrid")
DEPTH = 10


def load_questions(name: str = "main") -> list[dict]:
    return [json.loads(line) for line in QUESTION_FILES[name].read_text(encoding="utf-8").splitlines()]


def evidence_found(quotes: list[str], chunks: list[Chunk]) -> list[bool]:
    """For each gold quote, whether one of the chunks contains it.

    Stricter than a section hit: long sections are split, so the right section can be
    retrieved without the part that answers the question.
    """
    texts = [chunk.text.replace("\n", " ") for chunk in chunks]
    return [any(quote in text for text in texts) for quote in quotes]


def score(gold: set[str], retrieved: list[set[str]]) -> dict[str, float]:
    """gold: section refs that answer the question. retrieved: refs held by each ranked chunk."""
    first = next((rank for rank, refs in enumerate(retrieved, start=1) if refs & gold), None)
    return {
        "hit@1": float(first is not None and first <= 1),
        "hit@3": float(first is not None and first <= 3),
        "hit@5": float(first is not None and first <= 5),
        "mrr@10": 1 / first if first else 0.0,
    }


def mean(rows: list[dict], metric: str) -> float:
    return sum(row[metric] for row in rows) / len(rows)


def results_name(base: str, question_set: str) -> str:
    return base if question_set == "main" else f"{question_set}_{base}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=QUESTION_FILES, default="main", dest="question_set")
    question_set = parser.parse_args().question_set
    questions = [q for q in load_questions(question_set) if q["gold"]]
    cache = load_cache()
    rewrites = {q["id"]: cache.get(cache_key(q["question"])) for q in questions}
    variants = [False, True] if all(rewrites.values()) else [False]
    runs = {}

    def evaluate(search) -> list[dict]:
        """search: question dict -> ranked chunks"""
        rows = []
        for q in questions:
            chunks = search(q)
            rows.append({
                "id": q["id"], "type": q["type"], "gold": q["gold"],
                "top5": [sorted(chunk.refs) for chunk in chunks[:5]],
                **score(set(q["gold"]), [chunk.refs for chunk in chunks]),
                "evidence@5": float(all(evidence_found(q["evidence"], chunks[:5]))),
            })
        return rows

    for strategy in ("fixed", "section"):
        retriever = Retriever(strategy)
        # "whole sections" is what the answering model reads; it needs section chunks to search.
        searches = {"": retriever.search}
        if strategy == "section":
            searches[" -> whole sections"] = retriever.search_sections
        for (suffix, search), method, rewritten in product(searches.items(), METHODS, variants):
            runs[f"{strategy} + {method}" + (" + rewrite" if rewritten else "") + suffix] = evaluate(
                lambda q: search(rewrites[q["id"]] if rewritten else q["question"], method, DEPTH)
            )
    plans = {q["id"]: pipeline.plan(q["question"], cached_only=True) for q in questions}
    if all(plans.values()):
        # The loop above ends on the section retriever, which version 2 uses too.
        runs["version 2: planned searches -> whole sections"] = evaluate(
            lambda q: pipeline.retrieve(retriever, q["question"], plans[q["id"]], DEPTH)
        )

    metrics = ["hit@1", "hit@3", "hit@5", "evidence@5", "mrr@10"]
    types = list(dict.fromkeys(q["type"] for q in questions))
    lines = [f"## Retrieval, {question_set} questions ({len(questions)} answerable questions)", ""]
    lines += ["| Chunking + method | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for name, rows in runs.items():
        lines.append(f"| {name} | " + " | ".join(f"{mean(rows, m):.2f}" for m in metrics) + " |")
    counts = {t: sum(q["type"] == t for q in questions) for t in types}
    lines += ["", "### hit@5 by question type", ""]
    lines += ["| Chunking + method | " + " | ".join(f"{t} (n={counts[t]})" for t in types) + " |", "|---" * (len(types) + 1) + "|"]
    for name, rows in runs.items():
        cells = [f"{mean([r for r in rows if r['type'] == t], 'hit@5'):.2f}" for t in types]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    RESULTS_DIR.mkdir(exist_ok=True)
    lines += ["", "hit@k: a chunk of a gold section is in the top k. evidence@5: the top 5 contain every gold quote."]
    table = "\n".join(lines) + "\n"
    name = results_name("retrieval", question_set)
    (RESULTS_DIR / f"{name}.md").write_text(table, encoding="utf-8")
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(table)
    for name, rows in runs.items():
        print(f"{name}: missed at 5 -> {[r['id'] for r in rows if not r['hit@5']]}")


if __name__ == "__main__":
    main()
