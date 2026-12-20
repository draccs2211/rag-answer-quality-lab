"""Answer-quality eval: faithfulness, correctness and refusals. Uses the OpenAI API.

    python -m eval.run_answers                        (version 2, development questions)
    python -m eval.run_answers --set heldout          (other question sets)
    python -m eval.run_answers --mode rewrite         (version 1: baseline or rewrite)
    python -m eval.run_answers --limit 3              (cheap smoke test, results not saved)
    python -m eval.run_answers --rejudge              (judge the correctness of saved answers again, after changing the judge)
    python -m eval.run_answers --rescore              (free: rebuild the reports from saved answers)
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from eval.judge import judge_correctness, judge_faithfulness
from eval.run_retrieval import evidence_found, load_questions, results_name
from raglab import pipeline
from raglab.answer import format_sources, generate, has_devanagari
from raglab.config import (
    ANSWER_MODEL, CHUNKING, JUDGE_MODEL, METHOD, PLAN_TOP_K, QUESTION_FILES, RESULTS_DIR, TOP_K,
)
from raglab.retrieval import Retriever
from raglab.rewrite import rewrite


MODES = {"baseline": "answers", "rewrite": "answers_rewrite", "plan": "answers_plan"}
SETUPS = {
    "baseline": f"version 1, {CHUNKING} + {METHOD}, top {TOP_K}",
    "rewrite": f"version 1, {CHUNKING} + {METHOD} + rewrite, top {TOP_K}",
    "plan": f"version 2, planned, top {PLAN_TOP_K}",
}


def retrieve(mode: str, retriever: Retriever, question: str) -> list:
    if mode == "plan":
        return pipeline.retrieve(retriever, question, pipeline.plan(question))
    query = rewrite(question) if mode == "rewrite" else question
    return retriever.search_sections(query, METHOD, TOP_K)


def answer(mode: str, question: dict, chunks: list) -> dict:
    text = question["question"]
    if mode == "plan":
        result = pipeline.answer(text, pipeline.plan(text), chunks)
        used = pipeline.cited(result, chunks)
    else:
        result = generate(text, chunks)
        used = [chunks[i - 1] for i in result.citations if 1 <= i <= len(chunks)]
    return {
        "id": question["id"], "type": question["type"], "question": text,
        "reference": question["reference"], "gold": question["gold"],
        "retrieved": [sorted(chunk.refs) for chunk in chunks],
        "evidence_found": evidence_found(question["evidence"], chunks),
        **result.model_dump(),
        "cites_gold": any(chunk.refs & set(question["gold"]) for chunk in used),
    }


def judge(mode: str, row: dict, chunks: list) -> dict:
    row["claims_judge"] = JUDGE_MODEL
    if row["answerable"]:
        sources = pipeline.format_sources(chunks) if mode == "plan" else format_sources(chunks)
        row["claims"] = [c.model_dump() for c in judge_faithfulness(row["question"], row["answer"], sources)]
    return judge_correct(row)


def judge_correct(row: dict) -> dict:
    row["correctness_judge"] = JUDGE_MODEL
    if row["answerable"] and row["gold"]:
        row["correctness"] = judge_correctness(row["question"], row["reference"], row["answer"]).model_dump()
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


def judged_by(rows: list[dict], key: str) -> str:
    """Saved answers can be older than the current judge, so the report names the one that was used."""
    return ", ".join(sorted({row.get(key, "gpt-4o-mini (version 1 prompt)") for row in rows}))


def report(rows: list[dict], setup: str = "") -> str:
    answerable = [r for r in rows if r["gold"]]
    unanswerable = [r for r in rows if not r["gold"]]
    answered = [r for r in rows if r["answerable"]]
    claims = [claim for r in answered for claim in r["claims"]]
    faithful = [r for r in answered if r["claims"] and all(c["supported"] for c in r["claims"])]
    correct = [r for r in answerable if r["outcome"] == "correct"]
    lines = [
        f"## Answers: {setup}", "",
        f"Answers by {ANSWER_MODEL}. Faithfulness judged by {judged_by(rows, 'claims_judge')}, "
        f"correctness by {judged_by(rows, 'correctness_judge')}.", "",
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


def finish(rows: list[dict], mode: str, question_set: str, save: bool):
    for row in rows:
        row["outcome"] = outcome(row)
    table = report(rows, f"{SETUPS[mode]}, {question_set} questions")
    print(table)
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        name = results_name(MODES[mode], question_set)
        (RESULTS_DIR / f"{name}.md").write_text(table, encoding="utf-8")
        (RESULTS_DIR / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def revisit(rejudge: bool):
    """Rebuild every saved report, judging correctness again if asked to, so that versions can be compared."""
    retriever = Retriever(CHUNKING)
    for question_set, mode in product(QUESTION_FILES, MODES):
        questions = {q["id"]: q for q in load_questions(question_set)}
        path = RESULTS_DIR / f"{results_name(MODES[mode], question_set)}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        retrieved = [retrieve(mode, retriever, row["question"]) for row in rows]
        for row, chunks in zip(rows, retrieved):
            if [sorted(chunk.refs) for chunk in chunks] != row["retrieved"]:
                raise SystemExit(f"{path.name} {row['id']}: retrieval has changed since this run, so re-run the eval.")
            row["evidence_found"] = evidence_found(questions[row["id"]]["evidence"], chunks)
            row["reference"] = questions[row["id"]]["reference"]
        if rejudge:
            with ThreadPoolExecutor(4) as pool:
                rows = list(pool.map(judge_correct, rows))
        finish(rows, mode, question_set, save=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, default="plan")
    parser.add_argument("--set", choices=QUESTION_FILES, default="main", dest="question_set")
    parser.add_argument("--limit", type=int, help="only run the first N questions, without saving")
    parser.add_argument("--rejudge", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if args.rescore or args.rejudge:
        revisit(args.rejudge)
        return
    questions = load_questions(args.question_set)[: args.limit]
    retriever = Retriever(CHUNKING)
    retrieved = [retrieve(args.mode, retriever, q["question"]) for q in questions]

    def run(question: dict, chunks: list) -> dict:
        return judge(args.mode, answer(args.mode, question, chunks), chunks)

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, questions, retrieved))
    finish(rows, args.mode, args.question_set, save=args.limit is None)


if __name__ == "__main__":
    main()
