"""Rewrite a question into English statutory wording before searching.

Rewrites are cached in data/rewrites.json and committed, so the retrieval eval stays free
to re-run. Editing the prompt changes the cache key, so stale rewrites are never used.
"""
import hashlib
import json

from pydantic import BaseModel

from raglab.answer import ask_structured
from raglab.config import ANSWER_MODEL, ROOT

CACHE_FILE = ROOT / "data" / "rewrites.json"
PROMPT = """Rewrite the user's question as one English search query for a database of Indian Acts.
Translate it if needed, and replace everyday words with the terms a statute would use.
Keep every Act name, year and section number that the user gives. Never add an Act name, section
number, figure or answer that the user did not give. If the question asks several things, cover all."""


class Rewrite(BaseModel):
    query: str


def load_cache() -> dict[str, str]:
    return json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}


def cache_key(question: str) -> str:
    return hashlib.sha256(f"{ANSWER_MODEL}\n{PROMPT}\n{question}".encode()).hexdigest()[:16]


def rewrite(question: str) -> str:
    cache = load_cache()
    key = cache_key(question)
    if key not in cache:
        cache[key] = ask_structured(ANSWER_MODEL, PROMPT, question, Rewrite).query
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache[key]
