"""Shared inputs for the eval scripts (eval_collections.py, eval_phrases.py).

Each question is routed (classify + rewrite, as the app does) and its query
embedded once. Both are cached in eval/retrieval_inputs.json, so a run before
a change and one after search exactly the same inputs, and a re-run costs
nothing.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.backend.main import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    Message,
    route_question,
    trim_history,
)

INPUTS = PROJECT_ROOT / "eval" / "retrieval_inputs.json"


class CachedEmbeddings(Embeddings):
    """Serves cached question embeddings; embeds (and caches) anything new."""

    def __init__(self, cache: dict[str, list[float]]):
        self.cache = cache
        self.real = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        if text not in self.cache:
            self.cache[text] = self.real.embed_query(text)
        return self.cache[text]

    async def aembed_query(self, text):
        if text not in self.cache:
            self.cache[text] = await self.real.aembed_query(text)
        return self.cache[text]


async def prepare_inputs(items, refresh: bool) -> dict:
    cache = json.loads(INPUTS.read_text(encoding="utf-8")) if INPUTS.exists() and not refresh else {}
    chat = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    for item in items:
        if item["id"] in cache:
            continue
        history = trim_history([Message(**m) for m in item.get("history", [])])
        decision = await route_question(item["question"], history, chat)
        cache[item["id"]] = {
            "intent": decision.intent,
            "query": decision.query,
            "embedding": await embedder.aembed_query(decision.query),
        }
    INPUTS.parent.mkdir(exist_ok=True)
    INPUTS.write_text(json.dumps(cache), encoding="utf-8")
    return cache
