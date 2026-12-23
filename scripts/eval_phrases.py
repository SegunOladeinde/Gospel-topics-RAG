"""Passage search before and after the name/phrase boost, on the real store.

Runs each question through the app's passage search (main.search_passages:
the deployed pgvector_bm25 retriever, then passage_cards) twice: once with
the name/phrase boost, the names that stand for a passage and the spelled-out
counts switched off (as on main), and once as the branch has them. Prints the
cards' order and writes both to the output file.

Question embeddings are cached in eval/phrase_embeddings.json, so a re-run
costs nothing; the first run embeds 10-odd questions (well under $0.0001).

Usage:
    uv run python scripts/eval_phrases.py eval/phrases.json
"""

import argparse
import asyncio
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from src.backend import costs
from src.backend.database import get_session_factory
from src.backend.main import Caller, build_pgvector_bm25, search_passages
from src.backend.retrieval import keyword, phrases, references
from src.backend.retrieval.pgvector import SqlTransport

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from eval_retrieval import CachedEmbeddings

QUESTIONS = [
    "Who was the brother of Jared?",
    "What happened at Liberty Jail?",
    "Does the Word of Wisdom forbid coffee and tea?",
    "What is the significance of the Urim and Thummim?",
    "Who was Emma Smith?",
    "Who were the sons of Mosiah?",
    "What happened in Zion's Camp?",
    "What is the law of Moses?",
    "What were the 16 stones?",
    "What is Moroni's promise at the end of the Book of Mormon?",
]
CACHE = PROJECT_ROOT / "eval" / "phrase_embeddings.json"


def as_on_main() -> ExitStack:
    """The boost, the passage names and the counts switched off."""
    stack = ExitStack()
    stack.enter_context(patch.object(references, "query_phrases", lambda q: []))
    stack.enter_context(patch.object(references, "query_references", references.find_references))
    stack.enter_context(patch("src.backend.retrieval.pgvector.topic_phrases", lambda q: []))
    stack.enter_context(patch("src.backend.retrieval.pgvector.query_references", references.find_references))
    stack.enter_context(patch("src.backend.retrieval.pgvector.named_references", lambda q: []))
    stack.enter_context(patch.object(keyword, "spell_counts", lambda q: q))
    return stack


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    costs.set_spending("eval")
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    embeddings = CachedEmbeddings(cache)
    retriever = build_pgvector_bm25(SqlTransport(get_session_factory()), embeddings)
    guest = Caller(identifier="eval", is_guest=True, is_admin=False)
    result = {}
    for question in QUESTIONS:
        with as_on_main():
            before = await search_passages(question, retriever, guest)
        after = await search_passages(question, retriever, guest)
        result[question] = {"phrases": phrases.query_phrases(question),
                            "before": [f"{c.label}: {c.title}" for c in before],
                            "after": [f"{c.label}: {c.title}" for c in after]}
        print(f"\n{question}   phrases={result[question]['phrases']}")
        for i, (b, a) in enumerate(zip(result[question]["before"], result[question]["after"], strict=False), 1):
            print(f"  {i}. {b[:62]:<64} -> {a[:62]}")
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
