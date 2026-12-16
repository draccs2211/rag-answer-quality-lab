"""Test the faithfulness judge on answers whose label is known. Uses the OpenAI API (30 calls).

Each reference answer should pass; each deliberately corrupted version should fail.

    python -m eval.check_judge
"""
import json
from concurrent.futures import ThreadPoolExecutor

from eval.judge import judge_faithfulness
from eval.run_retrieval import load_questions
from raglab.chunking import load_acts
from raglab.config import RESULTS_DIR, ROOT


def main():
    sections = {
        f"{act['doc_id']}#{s['section']}": f"{act['title']} - Section {s['section']}. {s['heading']}\n{s['text']}"
        for act in load_acts() for s in act["sections"]
    }
    questions = {q["id"]: q for q in load_questions()}
    lines = (ROOT / "eval" / "judge_check.jsonl").read_text(encoding="utf-8").splitlines()
    cases = []
    for item in map(json.loads, lines):
        question = questions[item["id"]]
        sources = "\n\n".join(sections[ref] for ref in question["gold"])
        cases.append({"id": item["id"], "kind": "faithful", "answer": question["reference"], "sources": sources})
        cases.append({"id": item["id"], "kind": item["error"], "answer": item["corrupted"], "sources": sources})

    def run(case):
        claims = judge_faithfulness(case["answer"], case.pop("sources"))
        case["judged_faithful"] = bool(claims) and all(c.supported for c in claims)
        case["claims"] = [c.model_dump() for c in claims]
        return case

    with ThreadPoolExecutor(4) as pool:
        cases = list(pool.map(run, cases))

    good = [c for c in cases if c["kind"] == "faithful"]
    bad = [c for c in cases if c["kind"] != "faithful"]
    report = "\n".join([
        "## Judge check", "",
        "| Known label | Cases | Judged correctly |", "|---|---|---|",
        f"| Faithful (reference answers) | {len(good)} | {sum(c['judged_faithful'] for c in good)} |",
        f"| Unfaithful (corrupted answers) | {len(bad)} | {sum(not c['judged_faithful'] for c in bad)} |", "",
        "Judge mistakes: " + (", ".join(
            f"{c['id']} ({c['kind']})" for c in cases if c["judged_faithful"] != (c["kind"] == "faithful")
        ) or "none"),
    ]) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "judge_check.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / "judge_check.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
