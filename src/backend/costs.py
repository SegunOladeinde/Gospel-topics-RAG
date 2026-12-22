"""The estimated cost of every OpenAI call, logged to ai_cost_logs.

The budget guard (budget.py) sums these rows, so the app keeps to its own
budget without limits on the OpenAI account (it's shared with other projects).

- Chat calls (answers, claim checks, routing, eval judges): CostCallback is
  attached to each ChatOpenAI and logs the tokens the API reports.
- Embeddings (questions, ingestion): TrackedEmbeddings wraps the embedder and
  estimates tokens from the text (about 4 characters a token), since the
  embeddings API's usage isn't passed on by LangChain.

What a call was for (answer, search, eval, ingestion) and who asked come from
spending(), a context set around the work. Rows are written by one background
thread, so logging never holds up an answer; a failed write is logged and
dropped, never raised.
"""

import atexit
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings

from src.backend.database import AiCostLog

logger = logging.getLogger(__name__)

# USD per million tokens: (input, output). Longest matching prefix wins, so
# "gpt-4o-mini-2024-07-18" is priced as gpt-4o-mini, not gpt-4o.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "text-embedding-3-small": (0.02, 0.0),
}
CHARS_PER_TOKEN = 4


def price(model: str) -> tuple[float, float]:
    matches = [name for name in PRICES if model.startswith(name)]
    if not matches:
        logger.warning("No price for model %r; its calls are logged at $0.", model)
        return 0.0, 0.0
    return PRICES[max(matches, key=len)]


def estimate_usd(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    input_price, output_price = price(model)
    return (input_tokens * input_price + output_tokens * output_price) / 1e6


@dataclass(frozen=True)
class Spending:
    purpose: str = "other"
    user_identifier: str | None = None
    is_admin: bool = False


# Spending is a frozen dataclass, so the shared default can't be mutated.
_current: ContextVar[Spending] = ContextVar("ai_spending", default=Spending())  # noqa: B039


@contextmanager
def spending(purpose: str, user_identifier: str | None = None, is_admin: bool = False) -> Iterator[None]:
    """Calls made inside are logged with this purpose and caller."""
    token = _current.set(Spending(purpose, user_identifier, is_admin))
    try:
        yield
    finally:
        _current.reset(token)


def set_spending(purpose: str, user_identifier: str | None = None, is_admin: bool = False) -> None:
    """Like spending(), for the rest of the current task (e.g. a streaming response's generator)."""
    _current.set(Spending(purpose, user_identifier, is_admin))


class CostLedger:
    """Writes AiCostLog rows. synchronous=True writes before returning (tests)."""

    def __init__(self, session_factory, synchronous: bool = False):
        self.session_factory = session_factory
        self.synchronous = synchronous
        self._executor = None if synchronous else ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-costs")

    def record(self, kind: str, model: str, input_tokens: int, output_tokens: int) -> float:
        context = _current.get()  # read here: the writer thread has its own context
        usd = estimate_usd(model, input_tokens, output_tokens)
        row = {"purpose": context.purpose, "kind": kind, "model": model, "input_tokens": input_tokens,
               "output_tokens": output_tokens, "usd": usd, "user_identifier": context.user_identifier,
               "is_admin": context.is_admin}
        if self._executor is None:
            self._write(row)
        else:
            self._executor.submit(self._write, row)
        return usd

    def _write(self, row: dict) -> None:
        try:
            with self.session_factory() as db:
                db.add(AiCostLog(**row))
                db.commit()
        except Exception:
            logger.warning("Couldn't log an AI cost row %s.", row, exc_info=True)

    def flush(self) -> None:
        """Wait for queued rows (scripts call this before exiting)."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-costs")


_ledger: CostLedger | None = None


def configure(session_factory, synchronous: bool = False) -> CostLedger | None:
    """Start logging to this database (None: stop logging). Returns the ledger."""
    global _ledger
    if _ledger is not None:
        _ledger.flush()
    _ledger = CostLedger(session_factory, synchronous) if session_factory is not None else None
    return _ledger


def flush() -> None:
    if _ledger is not None:
        _ledger.flush()


atexit.register(flush)


_spent = 0.0  # by this process, logged or not (scripts cap their spend with it)


def spent() -> float:
    """USD this process has spent on OpenAI calls so far."""
    return _spent


def record(kind: str, model: str, input_tokens: int, output_tokens: int = 0) -> float:
    """Log one call's estimated cost (only counted until configure()); returns it in USD."""
    global _spent
    usd = estimate_usd(model, input_tokens, output_tokens) if _ledger is None \
        else _ledger.record(kind, model, input_tokens, output_tokens)
    _spent += usd
    return usd


class CostCallback(BaseCallbackHandler):
    """Logs every chat completion's reported token usage."""

    # In the caller's own context (an executor thread would lose spending()).
    run_inline = True

    def __init__(self, model: str):
        self.model = model

    def on_llm_end(self, response, **kwargs) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                if not usage:
                    usage = ((response.llm_output or {}).get("token_usage") or {})
                    usage = {"input_tokens": usage.get("prompt_tokens", 0),
                             "output_tokens": usage.get("completion_tokens", 0)}
                model = (getattr(message, "response_metadata", None) or {}).get("model_name") or self.model
                record("chat", model, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


class TrackedEmbeddings(Embeddings):
    """An embedder whose calls are logged (tokens estimated from the text)."""

    def __init__(self, inner: Embeddings, model: str):
        self.inner = inner
        self.model = model

    def _log(self, texts: list[str]) -> None:
        record("embedding", self.model, sum(len(t) for t in texts) // CHARS_PER_TOKEN + len(texts))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.inner.embed_documents(texts)
        self._log(texts)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self.inner.embed_query(text)
        self._log([text])
        return vector

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = await self.inner.aembed_documents(texts)
        self._log(texts)
        return vectors

    async def aembed_query(self, text: str) -> list[float]:
        vector = await self.inner.aembed_query(text)
        self._log([text])
        return vector
