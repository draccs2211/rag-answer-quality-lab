"""LLM judges, using a different model from the one that writes the answers.

Faithfulness looks at the question and the sources; correctness at the question and the reference.
"""
from typing import Literal

from pydantic import BaseModel, Field

from raglab.config import JUDGE_MODEL
from raglab.llm import ask_structured

FAITHFULNESS = """You check whether an answer about Indian law is supported by its sources.
Split the answer into its separate legal claims: rules, periods, amounts, conditions, section numbers.
For each claim, copy the words in the sources that support it, then decide. A claim is unsupported if:
- it changes a number, period, amount, person or condition, or leaves out a condition so that it misleads;
- it gives a period or penalty for one step as if it were for another;
- it takes a rule from an Act that does not cover the situation in the question, or presents a repealed
  or different Act's rule as the rule of the Act asked about;
- it gives a section number that is not the one printed with that text;
- it says that a rule does not exist, when the sources merely do not show one.
Use only the sources, never your own knowledge.
Do not list as claims: restatements of the user's situation, plain conclusions that follow directly from
a supported claim, or statements that the sources lack information."""

CORRECTNESS = """You compare an answer about Indian law with a reference answer.
correct: states every fact that the question asks for, in agreement with the reference.
partial: states some of the facts asked for but misses others.
incorrect: contradicts the reference, misleads the reader, or gives none of the facts asked for.
The reference may contain extra facts that the question did not ask for, such as exceptions or
extensions. Missing those is fine. A period for a different step does not count as the period asked for.
Ignore style, language, and extra detail that does not contradict the reference."""


class Claim(BaseModel):
    claim: str
    evidence: str = Field(description="Supporting words copied from the sources, or empty")
    reason: str = Field(description="One short sentence")
    supported: bool


class Faithfulness(BaseModel):
    claims: list[Claim]


class Correctness(BaseModel):
    reason: str
    verdict: Literal["correct", "partial", "incorrect"]


def judge_faithfulness(question: str, answer: str, sources: str, model: str = JUDGE_MODEL) -> list[Claim]:
    user = f"Sources:\n{sources}\n\nQuestion: {question}\n\nAnswer:\n{answer}"
    return ask_structured(model, FAITHFULNESS, user, Faithfulness).claims


def judge_correctness(question: str, reference: str, answer: str, model: str = JUDGE_MODEL) -> Correctness:
    user = f"Question: {question}\n\nReference: {reference}\n\nAnswer: {answer}"
    return ask_structured(model, CORRECTNESS, user, Correctness)
