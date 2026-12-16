"""Regression tests for failures described in WRITEUP.md."""
import re

from raglab.answer import language_rule
from raglab.build_corpus import split_state_amendments
from raglab.chunking import load_acts, whole_section

ACTS = {act["doc_id"]: act for act in load_acts()}


def section(doc_id, number):
    return next(s for s in ACTS[doc_id]["sections"] if s["section"] == number)


def test_state_amendments_are_split_with_and_without_a_heading():
    assert split_state_amendments("National.\nSTATE AMENDMENT\nKerala\nx") == ("National.", "STATE AMENDMENT\nKerala\nx")
    text = "National.\nKerala\nSubstitution of Section 22A.\u2014For"
    assert split_state_amendments(text) == ("National.", "Kerala\nSubstitution of Section 22A.\u2014For")
    assert split_state_amendments("National.") == ("National.", "")


def test_no_state_law_is_left_in_the_national_text():
    marker = re.compile(r"STATE AMENDMENT|Vide (the )?(Jammu|Kerala|Karnataka|Assam|Uttar)")
    assert [(d, s["section"]) for d, act in ACTS.items() for s in act["sections"] if marker.search(s["text"])] == []
    assert sum("state_amendments" in s for act in ACTS.values() for s in act["sections"]) == 20


def test_d09_national_arbitration_deadline_is_kept_and_the_regional_one_removed():
    text = section("arbitration-1996", "29A")["text"]
    assert "twelve months from the date of completion of pleadings" in text
    assert "twelve months from the date the arbitral tribunal enters upon the reference" not in text


def test_m06_model_sees_licence_cancellation_together_with_its_condition():
    act = ACTS["sexual-harassment-workplace-2013"]
    text = whole_section(act, section(act["doc_id"], "26")).text
    assert "previously convicted" in text and "cancellation, of his licence" in text


def test_script_is_chosen_from_the_question():
    assert "Devanagari script." in language_rule("\u0926\u0939\u0947\u091c")
    assert "Latin alphabet only" in language_rule("Cheque bounce hone par kitni saza?")
