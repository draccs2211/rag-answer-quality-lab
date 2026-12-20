from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from raglab import llm


class Reply(BaseModel):
    text: str


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Replace OpenAI with a counter; every call reports 1,000 input and 100 output tokens."""
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(parsed=Reply(text="ok"), refusal=None)
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    monkeypatch.setattr(llm, "client", lambda: api)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "spend.json")
    monkeypatch.setattr(llm, "_reserved", 0.0)
    return calls


def test_cost_is_recorded_and_a_repeat_call_is_free(fake):
    for _ in range(2):
        assert llm.ask_structured("gpt-4o-mini", "s", "u", Reply).text == "ok"
    assert len(fake) == 1
    assert llm.spent() == pytest.approx(0.00021)


def test_no_call_is_made_once_it_could_pass_the_budget(fake, monkeypatch):
    monkeypatch.setattr(llm, "BUDGET_USD", 0.003)
    with pytest.raises(llm.BudgetExceeded):
        for i in range(100):
            llm.ask_structured("gpt-4o-mini", "s", str(i), Reply)
    assert 0 < len(fake) < 100
    assert llm.spent() <= 0.003
