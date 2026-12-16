import pytest

from eval.run_answers import outcome, report, wrong_script
from eval.run_retrieval import evidence_found, score
from raglab.chunking import Chunk


def test_hit_at_first_rank():
    assert score({"a#1"}, [{"a#1"}, {"a#2"}]) == {"hit@1": 1, "hit@3": 1, "hit@5": 1, "mrr@10": 1}


def test_same_section_number_in_another_act_is_a_miss():
    assert score({"a#1"}, [{"b#1"}])["hit@5"] == 0


def test_rank_six_counts_for_mrr_but_not_hit_at_5():
    result = score({"a#1"}, [{"x#1"}] * 5 + [{"a#1"}])
    assert result["hit@5"] == 0
    assert result["mrr@10"] == pytest.approx(1 / 6)


def chunk(text, section="1"):
    return Chunk("a", "Act", (section,), text)


def test_right_section_without_the_quoted_part_is_not_evidence():
    assert evidence_found(["fine of ten rupees"], [chunk("Section 1. Penalty")]) == [False]


def test_evidence_matches_across_a_line_break_and_is_checked_per_quote():
    chunks = [chunk("a fine of\nten rupees")]
    assert evidence_found(["fine of ten rupees", "two years"], chunks) == [True, False]


def row(gold=("a#1",), answerable=True, found=(True,), verdict="correct", question="Why?", answer="Because."):
    data = {"id": "X", "type": "t", "question": question, "answer": answer, "gold": list(gold),
            "answerable": answerable, "evidence_found": list(found)}
    if answerable:
        data |= {"correctness": {"verdict": verdict}, "claims": [{"supported": True}, {"supported": False}], "cites_gold": True}
    return data


@pytest.mark.parametrize("data, expected", [
    (row(), "correct"),
    (row(verdict="incorrect"), "incorrect, all evidence retrieved"),
    (row(verdict="partial", found=(True, False)), "partial, some evidence retrieved"),
    (row(answerable=False, found=(False,)), "refused, no evidence retrieved"),
    (row(gold=(), found=(), answerable=False), "correct refusal"),
    (row(gold=(), found=(), answerable=True), "answered but should refuse"),
])
def test_outcome_attributes_failures_to_a_stage(data, expected):
    assert outcome(data) == expected


@pytest.mark.parametrize("question, answer, expected", [
    ("Why?", "Because.", False),
    ("Why?", "\u0915\u094d\u092f\u094b\u0902\u0915\u093f", True),
    ("\u0915\u094d\u092f\u094b\u0902?", "\u0915\u094d\u092f\u094b\u0902\u0915\u093f", False),
])
def test_wrong_script(question, answer, expected):
    assert wrong_script(row(question=question, answer=answer)) is expected


def test_report_counts_one_bad_claim_as_an_unfaithful_answer():
    data = row()
    data["outcome"] = outcome(data)
    text = report([data])
    assert "claims supported by the sources | 1/2 (50%)" in text
    assert "every claim supported | 0/1 (0%)" in text


def test_editing_the_rewrite_prompt_invalidates_cached_rewrites(monkeypatch):
    from raglab import rewrite

    before = rewrite.cache_key("q")
    monkeypatch.setattr(rewrite, "PROMPT", "different")
    assert rewrite.cache_key("q") != before
