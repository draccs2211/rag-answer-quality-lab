import json
import re

import pytest

from raglab.build_corpus import find_sections
from raglab.chunking import CHUNKERS, load_acts
from raglab.config import QUESTION_FILES

ACTS = load_acts()
SECTIONS = {f"{act['doc_id']}#{s['section']}": s["text"] for act in ACTS for s in act["sections"]}
QUESTIONS = [json.loads(line) for path in QUESTION_FILES.values() for line in path.read_text(encoding="utf-8").splitlines()]


def test_corpus_has_at_least_20_documents():
    assert len(ACTS) >= 20


@pytest.mark.parametrize("act", ACTS, ids=lambda act: act["doc_id"])
def test_no_section_numbers_are_missing(act):
    """Regression test: a parser bug once silently dropped 244 sections."""
    numbers = {int(re.match(r"\d+", s["section"]).group()) for s in act["sections"]}
    missing = set(range(1, max(numbers) + 1)) - numbers
    assert not missing


def test_parser_reads_sections_inside_list_subheadings():
    raw = {"Chapters": {"0": {"ID": "CHAPTER I", "Subheadings": [{"Name": "X", "Sections": {"Section 9.": {}}}]}}}
    assert [label for _, label, _ in find_sections(raw)] == ["Section 9."]


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_gold_evidence_is_quoted_verbatim_from_the_gold_section(question):
    assert len(question["gold"]) == len(question["evidence"])
    for ref, quote in zip(question["gold"], question["evidence"]):
        assert quote in SECTIONS[ref].replace("\n", " ")


def test_question_ids_are_unique():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)


@pytest.mark.parametrize("strategy", CHUNKERS)
def test_every_gold_section_is_reachable_in_every_chunking(strategy):
    """Otherwise a config would be marked down for a labelling gap, not a retrieval miss."""
    reachable = {ref for act in ACTS for chunk in CHUNKERS[strategy](act) for ref in chunk.refs}
    assert {ref for q in QUESTIONS for ref in q["gold"]} <= reachable
