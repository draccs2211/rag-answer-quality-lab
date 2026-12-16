"""LLM judges. Faithfulness looks only at the sources; correctness only at the reference."""
from typing import Literal

from pydantic import BaseModel, Field

from raglab.answer import ask_structured
from raglab.config import JUDGE_MODEL

FAITHFULNESS = """You check whether an answer is supported by its sources.
Split the answer into separate factual claims. For each claim, find the words in the sources that
support it, then decide. A claim is supported only if the sources state it or it follows directly.
Any different number, duration, amount, Act, person or condition makes it unsupported.
Use only the sources, never your own knowledge, even if you believe the claim is true.
Skip statements that only say the sources lack information."""

CORRECTNESS = """You compare an answer about Indian law with a reference answer.
correct: gives the key facts of the reference and contradicts none of them.
partial: gives some key facts but misses others.
incorrect: contradicts the reference or gives none of its key facts.
Ignore style, language and extra detail that does not contradict the reference."""


class Claim(BaseModel):
    claim: str
    evidence: str = Field(description="Supporting words copied from the sources, or empty")
    supported: bool


class Faithfulness(BaseModel):
    claims: list[Claim]


class Correctness(BaseModel):
    reason: str
    verdict: Literal["correct", "partial", "incorrect"]


def judge_faithfulness(answer: str, sources: str) -> list[Claim]:
    return ask_structured(JUDGE_MODEL, FAITHFULNESS, f"Sources:\n{sources}\n\nAnswer:\n{answer}", Faithfulness).claims


def judge_correctness(question: str, reference: str, answer: str) -> Correctness:
    user = f"Question: {question}\n\nReference: {reference}\n\nAnswer: {answer}"
    return ask_structured(JUDGE_MODEL, CORRECTNESS, user, Correctness)
