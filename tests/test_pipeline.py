import pytest

from eval.check_judge import load_cases
from raglab import pipeline
from raglab.chunking import Chunk
from raglab.retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever("section")


def test_search_many_returns_distinct_whole_sections(retriever):
    chunks = retriever.search_many("gratuity after five years", [("continuous service", "gratuity-1972")], k=8)
    refs = [(c.doc_id, c.sections) for c in chunks]
    assert len(refs) == len(set(refs)) == 8


def test_one_query_per_part_finds_both_parts(retriever):
    """M06 asks who must set up a committee (s.4) and the fine for not doing so (s.26)."""
    act = "sexual-harassment-workplace-2013"
    planned = pipeline.Plan(language="english", searches=[
        pipeline.Search(text="Constitution of Internal Complaints Committee by employer", act=act),
        pipeline.Search(text="Penalty where employer fails to constitute an Internal Committee", act=act),
    ])
    chunks = pipeline.retrieve(retriever, "Who must set up an Internal Complaints Committee, and what is the fine?", planned)
    found = set().union(*(c.refs for c in chunks))
    assert {"sexual-harassment-workplace-2013#4", "sexual-harassment-workplace-2013#26"} <= found


def test_repealed_act_is_marked_and_current_act_is_not():
    text = pipeline.format_sources([Chunk("consumer-protection-1986", "", ("27",), "old"), Chunk("consumer-protection-2019", "", ("72",), "new")])
    assert "[Source A]\nREPEALED" in text and "[Source B]\nnew" in text


def test_judge_cases_load_with_both_labels_in_each_group():
    cases = load_cases()
    assert len(cases) == 46
    assert {(c["group"], c["faithful"]) for c in cases} == {(g, f) for g in ("planted", "real") for f in (True, False)}


def test_search_inside_one_act_returns_only_that_act_first(retriever):
    chunks = retriever.search_many("xyz", [("divorce by mutual consent", "special-marriage-1954")], k=1)
    assert chunks[0].refs == {"special-marriage-1954#28"}


def test_unknown_act_id_from_the_model_falls_back_to_all_acts(retriever):
    planned = pipeline.Plan(language="english", searches=[pipeline.Search(text="award of Lok Adalat", act="made-up")])
    assert len(pipeline.retrieve(retriever, "Lok Adalat award appeal", planned)) == 6


def test_cited_ignores_letters_that_do_not_exist():
    chunks = [Chunk("a", "", ("1",), "x"), Chunk("b", "", ("2",), "y")]
    result = pipeline.CheckedAnswer(checks=[], differences=[], answerable=True, answer="", citations=["B", "Z"])
    assert pipeline.cited(result, chunks) == [chunks[1]]


def test_source_letters_are_hidden_from_the_reader():
    assert pipeline.hide_letters("Within 30 days (Source A, Section 7).") == "Within 30 days (Section 7)."
    assert pipeline.hide_letters("Two years (Source B).") == "Two years."
    assert pipeline.hide_letters("Sources do not show it.") == "Sources do not show it."


def test_question_is_also_searched_inside_the_named_act(retriever):
    """The planner's wording missed how to claim unpaid wages; the user's own words find it."""
    question = "My company has not paid my salary for two months. Do I have any legal right to get it?"
    found = retriever.search_many(question, [("Wages to be paid at fixed intervals", "payment-of-wages-1936")], 6)
    assert any("payment-of-wages-1936#15" in chunk.refs for chunk in found)


@pytest.mark.parametrize("describes_situation, same_kind, answered", [
    (True, False, False),   # a landlord is not a promoter: stop
    (True, True, True),
    (False, False, True),   # "what does section 5 say" is about nobody: nothing to misapply
])
def test_gate_stops_only_misapplied_law(monkeypatch, describes_situation, same_kind, answered):
    draft = pipeline.CheckedAnswer(checks=[], differences=[], answerable=True, answer="Yes.", citations=["A"])
    gate = pipeline.Gate(describes_situation=describes_situation, rule_binds="", person_in_question="", same_kind=same_kind)
    monkeypatch.setattr(pipeline, "ask_structured",
                        lambda model, system, user, schema: gate if schema is pipeline.Gate else draft.model_copy())
    result = pipeline.answer("q", pipeline.Plan(language="english", searches=[]), [Chunk("a", "", ("1",), "x")])
    assert result.answerable is answered
    assert result.citations == (["A"] if answered else [])
