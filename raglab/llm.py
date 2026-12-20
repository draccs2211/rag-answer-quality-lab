"""All OpenAI calls go through here, so spending is capped and no call is paid for twice."""
import hashlib
import json
import threading
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from raglab.config import BUDGET_USD, ROOT

CACHE_DIR = ROOT / "data" / "llm_cache"
LEDGER = ROOT / "data" / "spend.json"
MAX_OUTPUT_TOKENS = 2000

# US dollars per 1M tokens (input, output), from developers.openai.com/api/docs/pricing, December 2026.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00)}

_lock = threading.Lock()
_reserved = 0.0


class BudgetExceeded(RuntimeError):
    pass


def cost(model: str, input_tokens: float, output_tokens: float) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def spent() -> float:
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def worst_case(model: str, text: str) -> float:
    """An upper bound: at most one token per UTF-8 byte would be extreme; 2 bytes per token is still cautious."""
    return cost(model, len(text.encode()) / 2 + 500, MAX_OUTPUT_TOKENS)


def reserve(amount: float):
    global _reserved
    with _lock:
        if spent() + _reserved + amount > BUDGET_USD:
            raise BudgetExceeded(
                f"Stopped before spending more: ${spent():.3f} used of ${BUDGET_USD:.2f} (BUDGET_USD in raglab/config.py)."
            )
        _reserved += amount


def settle(reserved: float, actual: float):
    global _reserved
    with _lock:
        _reserved -= reserved
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(json.dumps({"usd": spent() + actual}))


@lru_cache(maxsize=1)
def client() -> OpenAI:
    load_dotenv(ROOT / ".env")
    return OpenAI(max_retries=2, timeout=60)


def ask_structured(model: str, system: str, user: str, schema: type[BaseModel]):
    """Return a `schema` object. Identical calls are answered from data/llm_cache for free."""
    shape = json.dumps(schema.model_json_schema(), sort_keys=True)
    key = hashlib.sha256("\x00".join([model, system, user, shape]).encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return schema.model_validate_json(path.read_text(encoding="utf-8"))

    reserved = worst_case(model, system + user + shape)
    reserve(reserved)
    actual = reserved  # if the call fails midway, assume the worst
    try:
        completion = client().chat.completions.parse(
            model=model,
            temperature=0,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
        )
        actual = cost(model, completion.usage.prompt_tokens, completion.usage.completion_tokens)
    finally:
        settle(reserved, actual)
    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError(f"No structured output: {completion.choices[0].message.refusal}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(parsed.model_dump_json(), encoding="utf-8")
    return parsed
