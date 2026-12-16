"""Answer-quality eval: faithfulness, correctness and refusals. Uses the OpenAI API.

    python -m eval.run_answers --limit 3      (cheap smoke test, results not saved)
    python -m eval.run_answers                (all questions)
    python -m eval.run_answers --rewrite      (all questions, with query rewriting)
    python -m eval.run_answers --set heldout  (the held-out questions; works with --rewrite)
    python -m eval.run_answers --rescore      (free: rebuild the report from saved answers)
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from eval.judge import judge_correctness, judge_faithfulness
from eval.run_retrieval import evidence_found, load_questions, results_name
from raglab.answer import format_sources, generate, has_devanagari
from raglab.config import ANSWER_MODEL, CHUNKING, JUDGE_MODEL, METHOD, QUESTION_FILES, RESULTS_DIR, TOP_K
from raglab.retrieval import Retriever
from raglab.rewrite import rewrite


def evaluate(question: dict, chunks: list) -> dict:
    result = generate(question["question"], chunks)
    gold = set(question["gold"])
    row = {
        "id": question["id"], "type": question["type"], "question": question["question"],
        "reference": question["reference"], "gold": question["gold"],
        "retrieved": [sorted(chunk.refs) for chunk in chunks],
        "evidence_found": evidence_found(question["evidence"], chunks),
        **result.model_dump(),
    }
    if result.answerable:
        claims = judge_faithfulness(result.answer, format_sources(chunks))
        row["claims"] = [claim.model_dump() for claim in claims]
        cited = [chunks[i - 1].refs for i in result.citations if 1 <= i <= len(chunks)]
        row["cites_gold"] = any(refs & gold for refs in cited)
        if gold:
            row["correctness"] = judge_correctness(
                question["question"], question["reference"], result.answer
            ).model_dump()
    return row


def wrong_script(row: dict) -> bool:
    """True if an English or Hinglish question was answered in Hindi (Devanagari) script."""
    return has_devanagari(row["answer"]) and not has_devanagari(row["question"])


def outcome(row: dict) -> str:
    """One label per question, so every failure is attributed to a stage."""
    if not row["gold"]:
        return "answered but should refuse" if row["answerable"] else "correct refusal"
    found = row["evidence_found"]
    stage = "all" if all(found) else "some" if any(found) else "no"
    if not row["answerable"]:
        return f"refused, {stage} evidence retrieved"
    verdict = row["correctness"]["verdict"]
    if verdict == "correct":
        return "correct"
    return f"{verdict}, {stage} evidence retrieved"


def ratio(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def report(rows: list[dict], setup: str = "") -> str:
    answerable = [r for r in rows if r["gold"]]
    unanswerable = [r for r in rows if not r["gold"]]
    answered = [r for r in rows if r["answerable"]]
    claims = [claim for r in answered for claim in r["claims"]]
    faithful = [r for r in answered if r["claims"] and all(c["supported"] for c in r["claims"])]
    correct = [r for r in answerable if r["outcome"] == "correct"]
    lines = [
        f"## Answers: {setup}", "",
        f"Answers by {ANSWER_MODEL}, judged by {JUDGE_MODEL}, top {TOP_K} whole sections.", "",
        "| Metric | Result |", "|---|---|",
        f"| Faithfulness: claims supported by the sources | {ratio(sum(c['supported'] for c in claims), len(claims))} |",
        f"| Faithfulness: answers with every claim supported | {ratio(len(faithful), len(answered))} |",
        f"| Correct against the reference (answerable questions) | {ratio(len(correct), len(answerable))} |",
        f"| Answers citing a gold section | {ratio(sum(r['cites_gold'] for r in answered if r['gold']), sum(bool(r['gold']) for r in answered))} |",
        f"| Unanswerable questions correctly refused | {ratio(sum(not r['answerable'] for r in unanswerable), len(unanswerable))} |",
        "", "### Outcome by question type", "",
    ]
    in_latin = [r for r in answered if not has_devanagari(r["question"])]
    lines.insert(-3, f"| English/Hinglish questions answered in Hindi script | {ratio(sum(map(wrong_script, in_latin)), len(in_latin))} |")
    types = list(dict.fromkeys(r["type"] for r in rows))
    outcomes = sorted({r["outcome"] for r in rows})
    lines += ["| Outcome | " + " | ".join(types) + " | IDs if not correct |", "|---" * (len(types) + 2) + "|"]
    for label in outcomes:
        matching = [r for r in rows if r["outcome"] == label]
        ids = "" if label.startswith("correct") else ", ".join(r["id"] for r in matching)
        lines.append(f"| {label} | " + " | ".join(str(sum(r["type"] == t for r in matching)) for t in types) + f" | {ids} |")
    return "\n".join(lines) + "\n"


def finish(rows: list[dict], rewritten: bool, save: bool, question_set: str = "main"):
    for row in rows:
        row["outcome"] = outcome(row)
    table = report(rows, f"{CHUNKING} + {METHOD}" + (" + rewrite" if rewritten else "") + f", {question_set} questions")
    print(table)
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        name = results_name("answers_rewrite" if rewritten else "answers", question_set)
        (RESULTS_DIR / f"{name}.md").write_text(table, encoding="utf-8")
        (RESULTS_DIR / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def rescore():
    retriever = Retriever(CHUNKING)
    for question_set, rewritten in product(QUESTION_FILES, (False, True)):
        questions = {q["id"]: q for q in load_questions(question_set)}
        name = results_name("answers_rewrite" if rewritten else "answers", question_set)
        path = RESULTS_DIR / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            query = rewrite(row["question"]) if rewritten else row["question"]
            chunks = retriever.search_sections(query, METHOD, TOP_K)
            if [sorted(chunk.refs) for chunk in chunks] != row["retrieved"]:
                raise SystemExit(f"{name} {row['id']}: retrieval has changed since this run, so re-run the eval.")
            row.pop("retrieval_hit", None)
            row["evidence_found"] = evidence_found(questions[row["id"]]["evidence"], chunks)
        finish(rows, rewritten, save=True, question_set=question_set)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only run the first N questions, without saving")
    parser.add_argument("--rewrite", action="store_true", help="rewrite questions before searching")
    parser.add_argument("--rescore", action="store_true", help="rebuild reports from saved answers, no API calls")
    parser.add_argument("--set", choices=QUESTION_FILES, default="main", dest="question_set")
    args = parser.parse_args()
    if args.rescore:
        rescore()
        return
    questions = load_questions(args.question_set)[: args.limit]
    retriever = Retriever(CHUNKING)
    queries = [rewrite(q["question"]) if args.rewrite else q["question"] for q in questions]
    retrieved = [retriever.search_sections(query, METHOD, TOP_K) for query in queries]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(evaluate, questions, retrieved))
    finish(rows, args.rewrite, save=args.limit is None, question_set=args.question_set)


if __name__ == "__main__":
    main()
