"""Test a faithfulness judge on answers whose label is known. Uses the OpenAI API (46 calls per model).

planted: 15 reference answers, and 15 copies with an error put in on purpose.
real:    16 answers this system really gave, labelled by reading them (8 faithful, 8 not).

    python -m eval.check_judge                        (the judge in raglab/config.py)
    python -m eval.check_judge gpt-4o-mini gpt-4.1    (compare judges)
    python -m eval.check_judge --real                 (only the 16 real answers, which are the harder test)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from eval.judge import judge_faithfulness
from eval.run_retrieval import load_questions
from raglab.chunking import load_acts, whole_section
from raglab.config import JUDGE_MODEL, RESULTS_DIR, ROOT


def load_cases() -> list[dict]:
    sections = {f"{act['doc_id']}#{s['section']}": whole_section(act, s).text for act in load_acts() for s in act["sections"]}
    questions = {q["id"]: q for q in load_questions()}

    def read(name: str) -> list[dict]:
        return [json.loads(line) for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines()]

    cases = []
    for item in read("judge_check.jsonl"):
        q = questions[item["id"]]
        common = {"id": item["id"], "group": "planted", "question": q["question"], "sources": q["gold"]}
        cases.append({**common, "faithful": True, "why": "reference answer", "answer": q["reference"]})
        cases.append({**common, "faithful": False, "why": item["error"], "answer": item["corrupted"]})
    cases += [{**item, "group": "real"} for item in read("judge_check_real.jsonl")]
    for case in cases:
        case["sources"] = "\n\n".join(f"[{i}] {sections[ref]}" for i, ref in enumerate(case["sources"], start=1))
    return cases


def main():
    models = [arg for arg in sys.argv[1:] if arg != "--real"] or [JUDGE_MODEL]
    groups = ("real",) if "--real" in sys.argv else ("planted", "real")
    cases = [case for case in load_cases() if case["group"] in groups]
    lines = [
        "## Judge check", "", "Correct verdicts on answers whose label is known.", "",
        "| Judge | " + " | ".join(f"{g.title()}: faithful | {g.title()}: unfaithful" for g in groups) + " | Mistakes |",
        "|---" * (2 * len(groups) + 2) + "|",
    ]
    details = {}
    for model in models:
        def verdict(case):
            claims = judge_faithfulness(case["question"], case["answer"], case["sources"], model)
            return {"passed": bool(claims) and all(c.supported for c in claims), "claims": [c.model_dump() for c in claims]}

        with ThreadPoolExecutor(4) as pool:
            verdicts = list(pool.map(verdict, cases))
        cells = []
        for group in groups:
            for label in (True, False):
                chosen = [v["passed"] == label for c, v in zip(cases, verdicts) if (c["group"], c["faithful"]) == (group, label)]
                cells.append(f"{sum(chosen)}/{len(chosen)}")
        wrong = [f"{c['id']} ({c['why']})" for c, v in zip(cases, verdicts) if v["passed"] != c["faithful"]]
        lines.append(f"| {model} | " + " | ".join(cells) + f" | {'; '.join(wrong) or 'none'} |")
        details[model] = [
            {k: c[k] for k in ("id", "group", "faithful", "why", "answer")} | v for c, v in zip(cases, verdicts)
        ]
    report = "\n".join(lines) + "\n"
    print(report)
    name = "judge_check" if len(groups) == 2 else "judge_check_real"
    (RESULTS_DIR / f"{name}.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
