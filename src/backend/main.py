"""FastAPI backend for the LDS Doctrinal RAG System.

WHAT THIS FILE DOES, IN PLAIN ENGLISH
--------------------------------------
1.  When the server starts, it loads two pre-built search indexes from disk
    into memory: a FAISS index (good at "meaning" / semantic search) and a
    BM25 index (good at exact keyword matching). Both were built ahead of
    time by ``scripts/ingest.py`` from the scraped .txt files in ``data/raw/``.
2.  It exposes one endpoint, ``POST /api/v1/query``, that the Next.js
    frontend calls with a user's question.
3.  For every question, it searches both indexes, merges the results, and
    stuffs the most relevant text chunks into a prompt for OpenAI's
    ``gpt-4o-mini`` model, instructing it to answer *only* using that
    retrieved text (this is what keeps answers grounded in the real LDS
    source material instead of the model making things up).
4.  It returns the generated answer together with the list of source
    documents it was grounded in, so the frontend can show citations.

WHY INDEXES ARE LOADED ONCE AT STARTUP (NOT PER REQUEST)
----------------------------------------------------------
Loading a FAISS index and unpickling a BM25 index from disk is relatively
slow. If we did that inside the ``/query`` endpoint, every single request
would pay that cost, which would make the API feel sluggish. Instead we use
FastAPI's "lifespan" feature (see ``lifespan()`` below) to load everything
exactly once, right when the server boots up, and keep it in memory for as
long as the server is running.

HOW TO RUN THIS SERVER
-----------------------
From the project root, with the virtual environment managed by ``uv``:

    uv run uvicorn src.backend.main:app --reload --port 8000

The ``--reload`` flag is handy during development (the server restarts
automatically when you edit code), but you would drop it in production.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import logging.config
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import openai
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_ipaddr
from sqlalchemy import func, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response as StarletteResponse

from src.backend import answer_cache, costs
from src.backend.answer_rules import confusable_pairs_in, remove_interpretation
from src.backend.budget import budget_status, day_start, month_start
from src.backend.citations import (
    USED_MARKER,
    Correction,
    UsedMarkerFilter,
    check_references,
    split_used,
)
from src.backend.claims import NOT_FOUND, ClaimCheck, check_claims, declined
from src.backend.costs import CostCallback, TrackedEmbeddings, spending
from src.backend.database import AiCostLog, CachedAnswer, UserQueryLog, init_db
from src.backend.history import (
    ConversationDetail,
    ConversationSummary,
    delete_conversation,
    get_conversation,
    list_conversations,
    save_turn,
)
from src.backend.legacy_accounts import link_old_account
from src.backend.retrieval import (
    GroupedRetriever,
    PgvectorBm25Retriever,
    PgvectorRetriever,
    RestTransport,
    Retriever,
    SqlTransport,
)
from src.backend.retrieval.keyword import GENERIC_VERBS, collection_phrases
from src.backend.retrieval.refresh import KeywordIndexRefresher
from src.backend.source_links import SourceLink, source_link, source_link_for
from src.backend.usage import Usage, get_usage

# ---------------------------------------------------------------------------
# Server-side logging
# ---------------------------------------------------------------------------
# Configured once, at import time, before anything else might log. INFO so
# our own startup/shutdown messages are visible; ERROR-level entries (see the
# exception handlers below) always include the full stack trace via
# exc_info, regardless of this base level.
logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"default": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "default"}},
    "root": {"level": "INFO", "handlers": ["console"]},
})
logger = logging.getLogger(__name__)


# glibc gives each thread that allocates its own malloc arena, and freed
# memory stays in the arena it came from. FastAPI runs sync work and our
# to_thread calls on a pool of threads, so on Render (512 MB) RSS grew by
# tens of MB per arena. Two arenas, set at import before any worker thread
# starts, keep that in check. An explicit MALLOC_ARENA_MAX env var wins.
M_ARENA_MAX = -8  # mallopt parameter number from glibc's malloc.h
MALLOC_ARENAS = 2


def limit_malloc_arenas(arenas: int = MALLOC_ARENAS) -> bool:
    """Cap glibc's malloc arenas; True if applied (False off Linux/glibc)."""
    if os.getenv("MALLOC_ARENA_MAX"):
        return False
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6").mallopt(M_ARENA_MAX, arenas) == 1
    except (OSError, AttributeError):
        return False


limit_malloc_arenas()

# Load .env as early as possible, before any module-level `os.getenv()` call
# below (e.g. ALLOWED_ORIGINS) -- those run once at import time, which is
# *before* lifespan() executes, so if .env weren't loaded until lifespan()
# they'd always see the default/empty value instead of what's configured.
load_dotenv()

# Fail fast: OPENAI_API_KEY is required for both retrieval (OpenAIEmbeddings)
# and answer generation (ChatOpenAI). Checking this at import time -- before
# the indexes are loaded or the server starts accepting connections -- means
# a misconfigured deployment crashes immediately with a clear reason instead
# of booting "successfully" and then failing confusingly on the first request.
if not os.getenv("OPENAI_API_KEY"):
    logger.critical(
        "OPENAI_API_KEY is not set. The application cannot start without it "
        "-- add it to your .env file or the environment."
    )
    raise RuntimeError("Missing required environment variable: OPENAI_API_KEY")

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
# ``Path(__file__)`` is this file's own location: src/backend/main.py.
# We walk up three levels (backend -> src -> project root) so this code
# works no matter what directory you happen to run ``uvicorn`` from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DIR = PROJECT_ROOT / "data" / "index"
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"

# Must match the embedding model used to build the FAISS index in
# scripts/ingest.py. If these ever drift apart, similarity search silently
# produces bad results (the query vector and the stored vectors would be in
# different "spaces").
EMBEDDING_MODEL = "text-embedding-3-small"

# The chat model that turns retrieved context + the user's question into a
# final answer. gpt-4o-mini is fast and inexpensive, per CLAUDE.md.
CHAT_MODEL = "gpt-4o-mini"

# Model used for the cheap standalone-question rewrite step.
# Deliberately kept separate from CHAT_MODEL so we can swap it independently.
REWRITE_MODEL = "gpt-4o-mini"

# The model that checks each answer's claims against its passages
# (claims.check_claims). gpt-4o-mini keeps the app within its $3 a month
# (budget.py); CLAIM_CHECK_MODEL overrides it.
DEFAULT_CLAIM_CHECK_MODEL = "gpt-4o-mini"

# Longest answer the model may write, in tokens: caps the cost of one answer.
# The prompt asks for at most about 250 words, so it's rarely reached.
ANSWER_MAX_TOKENS = 500


def claim_check_model() -> str:
    return os.getenv("CLAIM_CHECK_MODEL", "").strip() or DEFAULT_CLAIM_CHECK_MODEL


# Answers that mention both sides of a pair of easily confused things
# (data/confusable_pairs.yaml: the 16 stones and the interpreters, the seer
# stone and the Urim and Thummim, the Father and the Son, the Nephis, the
# Moronis) have their claims checked by a larger model, which is better at
# catching a link between the two that no single passage makes. Every other
# answer is checked by CLAIM_CHECK_MODEL (gpt-4o-mini).
#   CLAIM_ESCALATION_ENABLED  true (default) or false
#   CLAIM_ESCALATION_MODEL    the larger model (default gpt-4o)
# Each answer's log says which model checked it; its cost counts in the budget.
DEFAULT_CLAIM_ESCALATION_MODEL = "gpt-4o"
ESCALATED_CHECK_TIMEOUT_SECONDS = 20.0


def claim_escalation_model() -> str | None:
    if os.getenv("CLAIM_ESCALATION_ENABLED", "true").strip().lower() in ("false", "0", "no", "off"):
        return None
    name = os.getenv("CLAIM_ESCALATION_MODEL", "").strip() or DEFAULT_CLAIM_ESCALATION_MODEL
    return None if name.lower() == "off" else name

# Longest question we'll answer. The UI caps its input at the same length;
# this is the server-side guarantee. (Message.content allows more because
# replayed assistant answers can be longer.)
MAX_QUESTION_CHARS = 2000
QUESTION_TOO_LONG_DETAIL = (
    f"That question is a bit long. Please keep it under {MAX_QUESTION_CHARS:,} characters."
)

# How many chunks each retriever should fetch before we merge and hand them
# to the LLM. More chunks = more context, but also a bigger/slower prompt.
CHUNKS_PER_RETRIEVER = 4

# Comma-separated list of origins allowed to call this API (see CORS setup
# below), e.g. "https://app.example.com,https://staging.example.com" in
# production. Defaults to the local Next.js dev server so `uv run uvicorn
# ...` still works out of the box without any .env changes.
DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000"


def parse_allowed_origins(raw: str | None) -> list[str]:
    """Split ALLOWED_ORIGINS into exact origins CORSMiddleware can match.

    Browsers send ``Origin`` as scheme://host[:port] with no path and no
    trailing slash, and the middleware compares strings exactly. So spaces
    and trailing slashes from a hand-typed value would silently block the
    frontend. Strip both, drop empty entries and duplicates.
    """
    origins = (part.strip().rstrip("/") for part in (raw or DEFAULT_ALLOWED_ORIGINS).split(","))
    return list(dict.fromkeys(origin for origin in origins if origin))


ALLOWED_ORIGINS = parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))

SYSTEM_PROMPT = (
    "You are a warm, knowledgeable gospel-study companion. "
    "You speak in a friendly, encouraging tone — like a trusted friend "
    "who has studied LDS scriptures, Gospel Topics, the Institute manuals "
    "and Church history deeply. "
    "When the user asks follow-up questions, acknowledge what was said "
    "before and build naturally on the conversation. "
    "Answer ONLY from the numbered reference passages that come with each "
    "question: use no outside knowledge, and don't speculate or fill gaps. "
    "Every statement you make must be supported by those passages. Never "
    "invent names, dates, numbers, places or quotations; use only the ones "
    "the passages give. If the passages don't answer the question, reply "
    f"exactly \"{NOT_FOUND}\" and then suggest one related question they "
    "could answer, in a single short sentence; don't describe the passages. "
    "Write as if you simply know the material: never mention the passages "
    "themselves, the \"context\", \"documents\", \"sources provided\", or "
    "\"the text above\". Instead, cite naturally by name when it helps, "
    "e.g. \"The Bible Dictionary explains...\", \"In the Topical Guide "
    "under Faith...\", \"Gospel Topics notes...\", \"The Book of Mormon "
    "institute manual explains...\" or \"Church History Topics recounts...\". "
    "When a passage discusses specific verses (e.g. \"Alma 32:21\"), cite "
    "those references in your answer. Cite a scripture reference ONLY if it "
    "appears in the passages, exactly as they give it, next to what you say "
    "about it; never guess or work out verse numbers yourself. "
    "Keep answers to at most about 250 words. "
    "Don't connect two different things (say that one is the other, or "
    "that one is part of or the same as the other) unless a single passage "
    "makes that connection; verses listed together in a passage may be "
    "about different things. "
    "Don't add interpretation or purpose the passages don't state "
    "(\"indicating...\", \"showing that...\", \"which allows...\"), details "
    "they don't give, or a summing-up conclusion they don't draw. When "
    "unsure, quote or closely paraphrase the passage, with the scripture "
    "reference it gives. "
    "Occasionally (not every message) remind the user that personal "
    "prayer and the Holy Spirit are the ultimate witnesses of truth, "
    "and note that you are not an official resource of "
    "The Church of Jesus Christ of Latter-day Saints."
)

# System prompt for route_question()'s one model call (only made when there
# is earlier conversation): decide the intent and produce the search query
# together, instead of a classify call followed by a rewrite call.
ROUTER_PROMPT = """You route the latest message in a gospel-study chat and prepare it for search.

Return two fields:

intent:
  CHITCHAT      - the message is ONLY a greeting, thanks, compliment or small
                  talk, with no question or request at all.
  RAG_FOLLOWUP  - a question that needs the earlier conversation to make sense
                  (e.g. "Why should I keep it?", "Can you share scriptures about that?").
  RAG_NEW_TOPIC - a new gospel question that makes sense on its own.
  Small talk combined with ANY question or request (e.g. "Thanks! And what
  about tithing?") is never CHITCHAT.

standalone_question:
  The latest message rewritten as one self-contained question for searching a
  document database: replace pronouns and references ("it", "that topic") with
  what they refer to in the conversation, and drop any greeting or thanks."""


# Lightweight system prompt for the CHITCHAT branch — no RAG context needed.
CHITCHAT_SYSTEM_PROMPT = (
    "You are a warm, friendly gospel-study companion. "
    "The user has sent a conversational message (a greeting, thank-you, or "
    "compliment). Respond naturally and warmly in one or two sentences. "
    "Do not cite scriptures or source documents — this is just friendly chat."
)


# ---------------------------------------------------------------------------
# Body-size guard middleware (Issue #6)
# ---------------------------------------------------------------------------
class ContentSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject requests whose Content-Length exceeds 1 MB before the body
    is parsed into memory, preventing RAM-exhaustion from oversized payloads."""

    _MAX_BYTES: int = 1_048_576  # 1 MB

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        content_length = request.headers.get("content-length")
        if content_length is not None:
            # A malformed header ("abc", "-1", "1e9") is the client's mistake:
            # answer 400 rather than letting int() raise into a 500.
            try:
                size = int(content_length)
            except ValueError:
                size = -1
            if size < 0:
                return StarletteResponse("Invalid Content-Length header.", status_code=400)
            if size > self._MAX_BYTES:
                return StarletteResponse(
                    "Request body too large (max 1 MB).", status_code=413
                )
        return await call_next(request)


# ---------------------------------------------------------------------------
# BM25 index integrity check (Issue #1)
# ---------------------------------------------------------------------------
def _verify_bm25_hash(path: Path) -> None:
    """SHA-256 integrity check before unpickling the BM25 index.

    If the ``BM25_INDEX_SHA256`` environment variable is set (in .env locally,
    or in the Render dashboard), compute the file's digest and
    compare with ``hmac.compare_digest`` (constant-time, no timing oracle).
    A mismatch aborts startup immediately.  If the variable is unset, a
    warning is logged and loading proceeds.

    To get the hash after building the index::

        python -c \
          "import hashlib; \
           print(hashlib.sha256(open('data/index/bm25.pkl','rb').read()).hexdigest())"
    """
    expected = os.getenv("BM25_INDEX_SHA256", "").strip().lower()
    if not expected:
        logger.warning(
            "BM25_INDEX_SHA256 environment variable is not set -- skipping the "
            "integrity check. Set it to the SHA-256 hex digest of "
            "data/index/bm25.pkl for tamper detection in production."
        )
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65_536), b""):
            h.update(block)
    actual = h.hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise RuntimeError(
            "BM25 index integrity check FAILED: data/index/bm25.pkl does not "
            "match BM25_INDEX_SHA256.\n"
            f"  Expected (BM25_INDEX_SHA256): {expected[:12]}...\n"
            f"  Actual (file on disk):        {actual[:12]}...\n"
            "If you rebuilt the index on purpose, set the BM25_INDEX_SHA256 "
            "environment variable (Render dashboard -> Environment, or .env "
            "locally) to the new full digest, printed by:\n"
            "  uv run python -c \"import hashlib; print(hashlib.sha256("
            "open('data/index/bm25.pkl','rb').read()).hexdigest())\"\n"
            "If you didn't rebuild it, the file may have been tampered with: "
            "don't start the app until it's restored from git."
        )
    logger.info("BM25 index integrity check passed.")


RETRIEVER_BACKENDS = ("faiss", "pgvector", "pgvector_bm25")

# pgvector_bm25: keyword-only hits less similar than this to the question are
# dropped. Chosen on the 30-question eval (scripts/eval_retrieval.py): 0.30
# removed an off-topic source without losing a relevant one; 0.35 and up
# started dropping relevant pages.
PGVECTOR_BM25_MIN_SIMILARITY = 0.30

# pgvector_bm25: how often to check whether the store changed and the
# in-memory BM25 index needs rebuilding (src/backend/retrieval/refresh.py).
# BM25_REFRESH_SECONDS=0 turns the check off (POST /admin/reindex still works).
DEFAULT_BM25_REFRESH_SECONDS = 600


def bm25_refresh_seconds() -> float:
    raw = os.getenv("BM25_REFRESH_SECONDS", "").strip()
    try:
        return max(float(raw), 0.0) if raw else DEFAULT_BM25_REFRESH_SECONDS
    except ValueError:
        logger.warning("BM25_REFRESH_SECONDS=%r isn't a number; using %ds.", raw, DEFAULT_BM25_REFRESH_SECONDS)
        return DEFAULT_BM25_REFRESH_SECONDS


# pgvector_bm25 with study collections (data/collections.yaml group: study):
# at most this many study passages are added to the core ones, and only
# those at least this similar to the question, or at least as similar as the
# best core passage. Chosen on the 45-question eval from caps 2-4 x
# thresholds 0.55/0.60, with and without the core-relative floor
# (scripts/eval_collections.py --tune, eval/phase_d_tuning.json): the only
# setting with at most one existing question worse that also beat the
# others on the new questions.
STUDY_MAX_PASSAGES = 2
STUDY_MIN_SIMILARITY = 0.60
STUDY_RELATIVE_TO_CORE = True
# When no core passage reaches STUDY_MIN_SIMILARITY, the study floor drops to
# this, and the study group's best keyword hit joins if it's at least
# STUDY_WEAK_CORE_KEYWORD_MIN similar. Chosen over a cap of 3, a lower floor
# alone, or always adding the keyword hit (tested on every eval question):
# the only option with no question worse, and it finds the manual section
# for "What did the brother of Jared see when the Lord touched the stones?".
STUDY_WEAK_CORE_FLOOR = 0.53
STUDY_WEAK_CORE_KEYWORD_MIN = 0.50


def collection_groups() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(core, study) collection names from data/collections.yaml; ((), ())
    if it can't be read, which searches every collection as one group."""
    from src.backend.ingestion.config import load_config

    try:
        collections = load_config().collections
    except Exception:
        logger.warning("Couldn't read data/collections.yaml; searching all collections together.", exc_info=True)
        return (), ()
    return (tuple(c.name for c in collections if c.group == "core"),
            tuple(c.name for c in collections if c.group == "study"))


def build_pgvector_bm25(
    transport, embeddings, max_added: int = STUDY_MAX_PASSAGES, min_added_similarity: float = STUDY_MIN_SIMILARITY
) -> PgvectorBm25Retriever | GroupedRetriever:
    """The pgvector_bm25 retriever: grouped when there are study collections.

    Its BM25 query also drops collection names ("what does the Bible
    Dictionary say about grace") and generic verbs ("increase"): they say
    where to look or how, not what about. Checked on the 30-question eval
    (scripts/eval_retrieval.py): no question worse.
    """
    def make(collections):
        return PgvectorBm25Retriever(
            transport,
            embeddings,
            k=CHUNKS_PER_RETRIEVER,
            min_similarity=PGVECTOR_BM25_MIN_SIMILARITY,
            drop_phrases=keyword_drop_phrases(),
            drop_words=GENERIC_VERBS,
            collections=collections,
        )

    core, study = collection_groups()
    if not core or not study:
        return make(None)
    return GroupedRetriever(make(core), make(study), max_added=max_added, min_similarity=min_added_similarity,
                            relative_to_core=STUDY_RELATIVE_TO_CORE, weak_core_floor=STUDY_WEAK_CORE_FLOOR,
                            weak_core_keyword_min_similarity=STUDY_WEAK_CORE_KEYWORD_MIN)


def keyword_drop_phrases() -> tuple[str, ...]:
    """Collection names left out of pgvector_bm25's BM25 query: the built-in
    ones plus every collection's name and label in data/collections.yaml, so
    a collection added later is covered without a code change."""
    from src.backend.ingestion.config import load_config

    try:
        collections = load_config().collections
    except Exception:
        logger.warning("Couldn't read data/collections.yaml; using the built-in collection names.", exc_info=True)
        collections = []
    return collection_phrases([value for c in collections for value in (c.name, c.label)])


def retriever_backend() -> str:
    backend = os.getenv("RETRIEVER_BACKEND", "faiss").strip().lower() or "faiss"
    if backend not in RETRIEVER_BACKENDS:
        raise RuntimeError(f"RETRIEVER_BACKEND must be one of {', '.join(RETRIEVER_BACKENDS)}, not {backend!r}")
    return backend


def load_retriever(session_factory=None) -> Retriever:
    """Set up passage search for RETRIEVER_BACKEND (see src/backend/retrieval).

    faiss (default): semantic search over the FAISS file plus BM25 keyword
    search, both loaded into memory from data/index/.
    pgvector: the same two searches inside Supabase Postgres (hybrid_search()),
    over the backend's database connection, or Supabase's REST API with
    SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY when there's no DATABASE_URL.
    Nothing is loaded into memory, and newly ingested collections are
    searchable without a redeploy.
    pgvector_bm25: semantic search in Supabase plus BM25 built in memory from
    the stored passages at startup (about 30 MB). Matched FAISS on every
    eval question; Postgres full-text ranking didn't.

    The embeddings client is created once here and reused for every question
    (it keeps its HTTP connection pool).
    """
    # Every question's embedding is logged to the AI budget (costs.py).
    embeddings = TrackedEmbeddings(OpenAIEmbeddings(model=EMBEDDING_MODEL, timeout=10.0), EMBEDDING_MODEL)
    backend = retriever_backend()
    if backend in ("pgvector", "pgvector_bm25"):
        if session_factory is not None:
            transport = SqlTransport(session_factory)
        elif os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY"):
            transport = RestTransport(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
        else:
            raise RuntimeError(
                f"RETRIEVER_BACKEND={backend} needs DATABASE_URL (or SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)."
            )
        if backend == "pgvector_bm25":
            retriever = build_pgvector_bm25(transport, embeddings)
        else:
            retriever = PgvectorRetriever(transport, embeddings, k=CHUNKS_PER_RETRIEVER)
        if not retriever.chunk_counts()["vector"]:
            logger.error("The pgvector store is empty: run scripts/ingest.py. Every question will find nothing.")
        return retriever

    if not INDEX_DIR.exists():
        raise RuntimeError(
            f"Index directory not found at {INDEX_DIR}. "
            "Run `uv run scripts/build_local_index.py` first to build the indexes."
        )
    _verify_bm25_hash(BM25_INDEX_PATH)
    # Imported here so the pgvector backends never load faiss.
    from src.backend.retrieval.local_index import load_local_retriever

    return load_local_retriever(INDEX_DIR, embeddings, k=CHUNKS_PER_RETRIEVER)


REQUIRED_ENV_VARS = ("OPENAI_API_KEY", "APP_API_KEY")
OPTIONAL_ENV_VARS = (
    "DATABASE_URL",
    "ALLOWED_ORIGINS",
    "BM25_INDEX_SHA256",
    "RATE_LIMIT_FAIL_CLOSED",
    "RETRIEVER_BACKEND",
    "BM25_REFRESH_SECONDS",
)


def log_startup_config() -> None:
    """Log the build commit and which env vars are set -- names only, never values."""
    def is_set(name: str) -> bool:
        return bool(os.getenv(name, "").strip())

    present = [name for name in REQUIRED_ENV_VARS + OPTIONAL_ENV_VARS if is_set(name)]
    missing_optional = [name for name in OPTIONAL_ENV_VARS if not is_set(name)]
    logger.info("Starting commit %s", current_commit())
    logger.info("CORS allowed origins: %s", ", ".join(ALLOWED_ORIGINS))
    logger.info("Env vars set: %s", ", ".join(present) or "(none)")
    if missing_optional:
        logger.info("Optional env vars not set: %s", ", ".join(missing_optional))
    for name in REQUIRED_ENV_VARS:
        if not is_set(name):
            # OPENAI_API_KEY is already enforced at import; a missing
            # APP_API_KEY means every /api/v1/query request gets a 401.
            logger.warning("Required env var %s is not set.", name)


def index_chunk_counts(retriever: Retriever) -> dict[str, int] | None:
    """Passages per index ({"vector": ..., "keyword": ...}), for the startup log."""
    if not isinstance(retriever, Retriever):
        return None  # e.g. a test stub
    return retriever.chunk_counts()


def log_index_counts(retriever: Retriever) -> None:
    """Log the loaded chunk counts. Diagnostics only: any error is logged as
    a warning and startup carries on, since the indexes themselves loaded."""
    try:
        counts = index_chunk_counts(retriever)
    except Exception:
        logger.warning("Could not count the loaded index chunks.", exc_info=True)
        return
    if counts:
        logger.info("Indexes loaded: %d vector chunks, %d keyword chunks.", counts["vector"], counts["keyword"])
        if counts["vector"] != counts["keyword"]:
            logger.warning("Vector and keyword chunk counts differ -- the indexes may be out of sync.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Run startup and shutdown code for the FastAPI app.

    Code before ``yield`` runs once, when the server starts. Code after
    ``yield`` runs once, when the server shuts down. This is the officially
    recommended place to load expensive resources (like our indexes) so
    they are ready in memory before the first request ever arrives.
    """
    # .env is already loaded at module import time (see top of file), which
    # covers OPENAI_API_KEY, APP_API_KEY, and ALLOWED_ORIGINS alike.

    log_startup_config()
    # Creates the app's tables if missing (and the pgvector store's schema).
    # None when DATABASE_URL is unset or invalid, which disables rate
    # limiting. Set up first: the pgvector backend searches through it.
    app.state.db_session_factory = await asyncio.to_thread(init_db)
    # Every OpenAI call's estimated cost goes to ai_cost_logs (the AI budget).
    costs.configure(app.state.db_session_factory)
    backend = retriever_backend()
    logger.info("Starting up: retriever backend %s...", backend)
    # Attached directly to FastAPI's own per-app state object -- no separate
    # global dict to keep in sync with the app's lifecycle. Populated once,
    # here, and only ever read from inside request handlers afterward.
    app.state.retriever = await asyncio.to_thread(  # Issue #4: never block the event loop
        load_retriever, app.state.db_session_factory
    )
    app.state.retriever_backend = backend
    log_index_counts(app.state.retriever)
    # pgvector_bm25 keeps a BM25 index in memory: rebuild it when the store
    # changes (automatic check, or POST /admin/reindex) instead of restarting.
    app.state.keyword_refresher = None
    if isinstance(app.state.retriever, (PgvectorBm25Retriever, GroupedRetriever)):
        app.state.keyword_refresher = KeywordIndexRefresher(app.state.retriever, bm25_refresh_seconds())
        app.state.keyword_refresher.start()
    app.state.chat_model = ChatOpenAI(
        model=CHAT_MODEL, temperature=0, max_tokens=ANSWER_MAX_TOKENS, stream_usage=True,
        callbacks=[CostCallback(CHAT_MODEL)],
    )
    app.state.claim_model = ChatOpenAI(
        model=claim_check_model(), temperature=0, callbacks=[CostCallback(claim_check_model())],
    )
    escalation = claim_escalation_model()
    app.state.escalation_model = ChatOpenAI(
        model=escalation, temperature=0, callbacks=[CostCallback(escalation)],
    ) if escalation else None
    logger.info("Claims are checked with %s; escalation to a larger model for answers that mention "
                "two easily confused things: %s.", claim_check_model(), escalation or "off")
    logger.info("Startup complete: retrieval is ready for queries.")

    yield  # <-- the app runs here, handling requests, until it shuts down

    logger.info("Shutting down: releasing in-memory indexes.")
    if app.state.keyword_refresher is not None:
        await app.state.keyword_refresher.stop()


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


def get_chat_model(request: Request) -> ChatOpenAI:
    return request.app.state.chat_model


def get_claim_model(request: Request) -> ChatOpenAI:
    return request.app.state.claim_model


def get_escalation_model(request: Request) -> ChatOpenAI | None:
    return getattr(request.app.state, "escalation_model", None)

def get_db(request: Request) -> Iterator[Session | None]:
    """Yield a DB session for one request (None if no database is configured).

    The ``with`` block closes the session even if the request raises.
    """
    session_factory = getattr(request.app.state, "db_session_factory", None)
    if session_factory is None:
        yield None
        return
    with session_factory() as db:
        yield db


def old_account_link(
    request: Request,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_user_email_sha256: str | None = Header(default="", alias="X-User-Email-Sha256"),
    db=Depends(get_db),
) -> None:
    """Moves a user's chats and usage from their old (Clerk) account the
    first time they sign in with the same verified email (legacy_accounts.py).
    Listed after verify_api_key, so it only runs for the Next.js server's
    requests: the browser can't send either header."""
    link_old_account(db, x_user_id or "", x_user_email_sha256)


RATE_LIMIT_UNAVAILABLE_DETAIL = (
    "We can't check your usage limit right now, so we can't answer just yet. "
    "Please try again in a few minutes."
)


def rate_limit_fail_closed() -> bool:
    """True if RATE_LIMIT_FAIL_CLOSED asks us to refuse requests (503) when
    the rate-limit database is unavailable. Read per request; default false."""
    return os.getenv("RATE_LIMIT_FAIL_CLOSED", "false").strip().lower() in {"1", "true", "yes"}


def rollback_quietly(db: Session) -> None:
    """Roll back after a failed DB call. If the connection is already gone,
    the rollback can fail too; that error is logged, not raised."""
    try:
        db.rollback()
    except SQLAlchemyError:
        logger.warning("Session rollback failed.", exc_info=True)



# ---------------------------------------------------------------------------
# FastAPI app setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="LDS Doctrinal RAG API",
    description="Retrieval-augmented question answering over LDS source texts.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS (Cross-Origin Resource Sharing) middleware is what allows a web page
# served from one of ALLOWED_ORIGINS (our Next.js frontend, wherever it's
# deployed) to make fetch() requests to this API, which runs on a different
# origin. Without this, the browser would block those requests for security
# reasons.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Issue #6: Reject oversized bodies before they are parsed into memory.
app.add_middleware(ContentSizeLimitMiddleware)

# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
# Issue #7: get_ipaddr reads X-Forwarded-For first, so the limit applies
# to real client IPs rather than the shared reverse-proxy IP.
limiter = Limiter(key_func=get_ipaddr)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ---------------------------------------------------------------------------
# API key authentication
# ---------------------------------------------------------------------------
def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency that gates a route behind a shared API key.

    The expected key lives in APP_API_KEY (set in .env, loaded via
    load_dotenv() in lifespan()). If it isn't configured at all, we fail
    closed (reject every request) rather than silently allowing anyone in.
    """
    expected_key = os.getenv("APP_API_KEY")
    # Issue #2: constant-time comparison prevents timing side-channel attacks.
    if not expected_key or not hmac.compare_digest(x_api_key or "", expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------
# Catches anything that isn't already handled by a more specific handler
# (FastAPI's own HTTPException handler, slowapi's RateLimitExceeded handler,
# or a local try/except). The real exception -- message and full stack
# trace -- goes to the server log only. The client always gets a generic,
# detail-free message, regardless of what actually went wrong internally.
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled exception on %s %s", request.method, request.url.path, exc_info=exc
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
# Pydantic models describe the exact shape of the JSON we expect to receive
# and send. FastAPI uses them to validate incoming requests automatically
# (e.g. rejecting a request with an empty question with a clear 422 error)
# and to generate interactive API docs at /docs.
class Message(BaseModel):
    """A single turn in the conversation, as kept by the frontend's chat state."""

    role: Literal["user", "assistant"] = Field(
        ...,
        description="Who sent this message: 'user' or 'assistant'.",
    )
    # max_length caps a single message at 8000 characters -- comfortably
    # larger than a typical AI response (2 000-5 000 chars) so that replaying
    # prior assistant turns does not trigger a 422 string_too_long error,
    # while still blocking unreasonably large blobs that would inflate costs.
    # Note: MAX_HISTORY_CHARS (4 000) is the separate LLM-replay budget;
    # this request-acceptance cap must always be >= that value.
    content: str = Field(
        ..., min_length=1, max_length=8000, description="The message text."
    )


class QueryRequest(BaseModel):
    """The JSON body the frontend sends to POST /api/v1/query.

    ``messages`` is the full conversation so far (oldest first), so the
    model can remember earlier turns. The last message must be the new
    question from the user -- it's the one we run retrieval against.
    """

    # max_length caps how many turns of history a single request can carry.
    # Combined with each message's own max_length, this bounds the total
    # size (and therefore cost) of any one request to the LLM.
    messages: list[Message] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Full conversation history, oldest first. Last entry is the new question.",
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Saved conversation to append this turn to (signed-in users). Omit to start a new one.",
    )


class PassageCard(BaseModel):
    """One passage shown in passage search mode."""

    id: str
    label: str  # the collection, e.g. "Topical Guide"
    title: str
    excerpt: str
    url: str | None


class SearchNotice(BaseModel):
    """Why the caller got passages instead of an AI answer, and when answers return."""

    reason: Literal["guest_limit", "user_limit", "daily_budget", "monthly_budget"]
    resets_at: datetime | None = None


class QueryResponse(BaseModel):
    """The JSON body we send back to the frontend."""

    answer: str = Field(..., description="The generated, grounded answer.")
    sources: list[str] = Field(
        default_factory=list,
        description="Names of the source documents the answer was grounded in.",
    )

    conversation_id: str | None = Field(
        default=None,
        description="The saved conversation this turn was added to; None for guests or without a database.",
    )
    usage: Usage | None = Field(
        default=None,
        description="The caller's question allowance after this question; None without a database.",
    )

    source_links: list[SourceLink] = Field(
        default_factory=list,
        description="Each source with a readable label and its churchofjesuschrist.org URL.",
    )
    verified: bool = Field(
        default=False,
        description="Every claim in the answer was checked against its sources and supported.",
    )
    check_failed: bool = Field(
        default=False,
        description="The claim check couldn't run (tried twice): show the answer as not fully verified.",
    )
    cached: bool = Field(default=False, description="A verified answer to the same question, reused at no AI cost.")
    mode: Literal["answer", "search"] = Field(
        default="answer",
        description="search: no AI answer (out of answers, or the AI budget is used up); passages has the "
        "most relevant passages and notice says why.",
    )
    passages: list["PassageCard"] = Field(default_factory=list)
    notice: "SearchNotice | None" = None

    @model_validator(mode="after")
    def _links_from_ids(self) -> "QueryResponse":
        # Callers that only know the ids get links built from them.
        if self.sources and not self.source_links:
            self.source_links = [source_link(source) for source in self.sources]
        return self


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
# Issue #5: in-process cache for route_question, keyed on the question plus
# a digest of the last INTENT_CACHE_TURNS messages: the same words can be a
# follow-up in one conversation and a new topic in another. FIFO eviction at
# _INTENT_CACHE_MAX entries.
_INTENT_CACHE: dict[tuple[str, str], "RouteDecision"] = {}
_INTENT_CACHE_MAX = 256
INTENT_CACHE_TURNS = 4

# Phrases that make up pure small talk. A message counts as CHITCHAT only if
# every clause in it is one of these (see is_pure_small_talk), so anything
# with a real question or request in it always goes to retrieval.
_SMALL_TALK_PHRASES = {
    "hi", "hello", "hey", "hi there", "hello there", "hey there", "greetings",
    "good morning", "good afternoon", "good evening", "good night",
    "thanks", "thank you", "thanks a lot", "thanks so much", "thank you so much",
    "thank you very much", "many thanks", "thx", "ty", "much appreciated",
    "i appreciate it", "appreciate it",
    "great", "great answer", "good answer", "nice", "awesome", "amazing",
    "perfect", "wonderful", "excellent", "cool", "that helps", "that helped",
    "that was helpful", "very helpful", "helpful", "got it", "i see",
    "ok", "okay", "alright", "sounds good", "makes sense",
    "bye", "goodbye", "see you", "see you later", "have a good day",
    "god bless", "god bless you",
}
_SMALL_TALK_CONNECTORS = {"and", "also", "so", "very", "really", "again", "oh", "wow"}
_SMALL_TALK_MAX_WORDS = max(len(phrase.split()) for phrase in _SMALL_TALK_PHRASES)
_WORDS = re.compile(r"[a-z']+")


def is_pure_small_talk(message: str) -> bool:
    """True only if the message is nothing but greetings / thanks / praise.

    The words must split cleanly into small-talk phrases (plus a few filler
    words like "and" or "so"): "Thanks!", "Hi, thank you so much!" and "ok
    thanks" are small talk; "Thanks! And what about tithing?" isn't, because
    "what about tithing" isn't. A question mark always means it isn't.
    """
    if "?" in message:
        return False
    words = _WORDS.findall(message.lower())
    if all(word in _SMALL_TALK_CONNECTORS for word in words):
        return False  # empty, or only filler like "and" / "so"
    # reachable[i]: the first i words split into phrases/connectors.
    reachable = [True] + [False] * len(words)
    for start in range(len(words)):
        if not reachable[start]:
            continue
        if words[start] in _SMALL_TALK_CONNECTORS:
            reachable[start + 1] = True
        for end in range(start + 1, min(start + _SMALL_TALK_MAX_WORDS, len(words)) + 1):
            if " ".join(words[start:end]) in _SMALL_TALK_PHRASES:
                reachable[end] = True
    return reachable[-1]


def _intent_cache_key(question: str, history: list[Message]) -> tuple[str, str]:
    recent = history[-INTENT_CACHE_TURNS:]
    digest = hashlib.sha256(
        "\x1e".join(f"{m.role}\x1f{m.content}" for m in recent).encode("utf-8")
    ).hexdigest()
    return question, digest


@dataclass(frozen=True)
class RouteDecision:
    """How to answer: the intent, and what to search for (unused for CHITCHAT)."""

    intent: str
    query: str


class _RouterOutput(BaseModel):
    intent: Literal["CHITCHAT", "RAG_FOLLOWUP", "RAG_NEW_TOPIC"]
    standalone_question: str = Field(description="The message as a self-contained search question.")


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def strip_leading_small_talk(question: str) -> str:
    """Drop opening pleasantries before searching.

    "Thanks! And what about tithing?" is searched as "And what about
    tithing?", so "Thanks" doesn't pull in keyword matches of its own.
    """
    sentences = _SENTENCE_END.split(question.strip())
    while len(sentences) > 1 and is_pure_small_talk(sentences[0]):
        sentences.pop(0)
    return " ".join(sentences)


async def route_question(question: str, history: list[Message], chat_model: ChatOpenAI) -> RouteDecision:
    """Decide how to answer the latest message, with as few model calls as possible.

    - Pure small talk (see is_pure_small_talk) is CHITCHAT, decided in code.
    - With no earlier conversation there's nothing to follow up on, and
      anything that isn't pure small talk is a real question: RAG_NEW_TOPIC,
      no model call. (Asking the model here only cost a second, and it
      sometimes labelled "Thanks! And what about tithing?" a follow-up to a
      conversation that didn't exist.)
    - Otherwise one structured-output call returns the intent and the
      standalone search question together. A CHITCHAT label is overridden,
      since the message isn't pure small talk.

    New topics are searched as asked (minus opening pleasantries), so the
    speculative search prepare_answer starts in parallel can be reused.
    Any model error falls back to RAG_NEW_TOPIC.
    """
    if is_pure_small_talk(question):
        return RouteDecision("CHITCHAT", question)
    as_asked = strip_leading_small_talk(question)
    if not history:
        return RouteDecision("RAG_NEW_TOPIC", as_asked)

    cache_key = _intent_cache_key(question, history)
    if cache_key in _INTENT_CACHE:
        logger.info("Intent cache hit for question=%r", question)
        return _INTENT_CACHE[cache_key]

    history_text = "\n".join(f"{m.role.capitalize()}: {m.content}" for m in history)
    try:
        router = chat_model.with_structured_output(_RouterOutput)
        output = await router.ainvoke([
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=f"Conversation history:\n{history_text}\n\nLatest message: {question}"),
        ])
        intent = output.intent
        if intent == "CHITCHAT":
            logger.info("Overriding CHITCHAT for a message with a question in it: %r", question)
            intent = "RAG_FOLLOWUP"
        if intent == "RAG_FOLLOWUP":
            decision = RouteDecision(intent, output.standalone_question.strip() or as_asked)
        else:
            decision = RouteDecision("RAG_NEW_TOPIC", as_asked)
    except Exception:
        logger.warning("route_question failed; defaulting to RAG_NEW_TOPIC.", exc_info=True)
        decision = RouteDecision("RAG_NEW_TOPIC", as_asked)

    logger.info("Routed %r as %s, searching %r", question, decision.intent, decision.query)
    if len(_INTENT_CACHE) >= _INTENT_CACHE_MAX:
        _INTENT_CACHE.pop(next(iter(_INTENT_CACHE)))
    _INTENT_CACHE[cache_key] = decision
    return decision


def format_context(documents: list[Document]) -> str:
    """Turn retrieved chunks into one text blob to paste into the prompt.

    Each chunk is numbered and labeled with its source ("[2] Topical Guide:
    Faith"), so the model can ground its answer in specific documents and
    say which ones it used (the USED line, see citations.py).
    """
    blocks = []
    for number, document in enumerate(documents, start=1):
        # The readable label ("Topical Guide: Faith"), so a natural citation
        # names the source the way the UI's chips do, not "topical_guide/faith".
        # The stored title when there is one: a manual section's title
        # ("Alma 32:21. Faith and Hope") can't be rebuilt from its id.
        source_label = source_link_for(
            describe_source(document), document.metadata.get("title"), document.metadata.get("url")
        ).label
        blocks.append(f"[{number}] {source_label}\n{document.page_content}")
    return "\n\n---\n\n".join(blocks)


_SAFE = re.compile(r"[^\w\-]")

def describe_source(document: Document) -> str:
    """Build a human-readable source label from a chunk's metadata.

    scripts/ingest.py tags every chunk with metadata like
    ``{"source": "topical_guide", "topic": "Faith"}`` (the folder name it
    came from, and the original filename without its extension). We combine
    those into a single readable string, e.g. "topical_guide/Faith".
    """
    metadata = document.metadata
    source = _SAFE.sub("_", str(metadata.get("source", "unknown")))
    topic = _SAFE.sub("_", str(metadata.get("topic", "unknown")))
    return f"{source}/{topic}"


def collect_unique_sources(documents: list[Document]) -> list[str]:
    """Return source labels for the given chunks, de-duplicated, in order."""
    labels = (describe_source(document) for document in documents)
    # dict.fromkeys() is a common Python trick to remove duplicates while
    # preserving the original order (a plain set() would not preserve order).
    return list(dict.fromkeys(labels))


def collect_unique_links(documents: list[Document]) -> list[SourceLink]:
    """One link per source, in order, using the page's real title and URL when
    the retriever provides them (pgvector) and the id otherwise (FAISS)."""
    links: dict[str, SourceLink] = {}
    for document in documents:
        source_id = describe_source(document)
        if source_id not in links:
            links[source_id] = source_link_for(
                source_id, document.metadata.get("title"), document.metadata.get("url")
            )
    return list(links.values())


def to_langchain_message(message: Message) -> HumanMessage | AIMessage:
    """Convert one frontend chat message into the LangChain message type
    the chat model expects, so prior turns are replayed as real
    conversation history rather than flattened into a single string.
    """
    if message.role == "assistant":
        return AIMessage(content=message.content)
    return HumanMessage(content=message.content)


# Issue #3 already caps each message at 1500 chars and the whole request at
# 20 messages, but replaying that much history on every turn -- on top of
# the retrieved RAG context -- still risks blowing the token budget and,
# in a long-running conversation, the model's context window. These two
# limits bound what actually gets replayed to the LLM, independent of what
# the client is allowed to send.
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 4000


def trim_history(history: list[Message]) -> list[Message]:
    """Bound the prior-turn history replayed to the LLM.

    Two layers, both oldest-first: a sliding window on message *count*
    (last MAX_HISTORY_MESSAGES messages), then a safety budget on total
    *character* length, in case a handful of near-max-length messages still
    add up to too much context after windowing.
    """
    original_count = len(history)
    windowed = deque(history[-MAX_HISTORY_MESSAGES:], maxlen=MAX_HISTORY_MESSAGES)

    total_chars = sum(len(message.content) for message in windowed)
    while total_chars > MAX_HISTORY_CHARS and windowed:
        dropped = windowed.popleft()
        total_chars -= len(dropped.content)

    logger.info(
        "History trimmed: kept %d of %d message(s), %d char(s) total.",
        len(windowed),
        original_count,
        total_chars,
    )
    return list(windowed)


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.get("/")
async def root() -> dict[str, str]:
    """Tiny landing response so a bare visit to the API isn't a 404."""
    return {"service": "gospel-topics-rag", "docs": "/docs", "health": "/health"}


# Upper bound on the database ping inside /health, so a slow or unreachable
# database can't make the health check itself hang.
HEALTH_DB_TIMEOUT_SECONDS = 2.0


def retriever_summary(state) -> dict | None:
    """Which backend answers searches and how many passages it holds."""
    retriever = getattr(state, "retriever", None)
    if retriever is None:
        return None
    try:
        counts = index_chunk_counts(retriever) or {}
    except Exception:  # noqa: BLE001 - health must never fail on this
        counts = {}
    summary = {"backend": getattr(state, "retriever_backend", None), "chunks": counts.get("vector")}
    refresher = getattr(state, "keyword_refresher", None)
    if refresher is not None:
        summary["keyword_index"] = {
            "rebuilding": refresher.rebuilding,
            "refreshed_at": refresher.refreshed_at.isoformat(timespec="seconds") if refresher.refreshed_at else None,
        }
    return summary


def process_memory_mb() -> float | None:
    """This process's resident memory (RSS) in MB, from /proc on Linux (Render);
    None where /proc isn't available (e.g. Windows)."""
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)  # reported in kB
    except (OSError, ValueError, IndexError):
        pass
    return None


def current_commit() -> str:
    """Short git commit of the running build (Render sets RENDER_GIT_COMMIT)."""
    return (os.getenv("RENDER_GIT_COMMIT") or "unknown")[:7]


def ping_db(session_factory) -> str:
    """Run ``SELECT 1``; return "ok" or "error" (details go to the log only)."""
    try:
        with session_factory() as db:
            db.execute(text("SELECT 1"))
        return "ok"
    except SQLAlchemyError:
        logger.warning("Health check: database ping failed.", exc_info=True)
        return "error"


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Health check for Render and uptime monitors.

    Unauthenticated and not rate-limited. Never calls OpenAI and never
    returns secrets. The only external call is a time-boxed ``SELECT 1``
    when a database is configured.

    Answers 200 whenever the indexes are loaded, even if the database is
    down: rate limiting fails open, so the app can still answer questions
    and Render shouldn't restart it. A database problem shows up as
    ``status: "degraded"`` / ``db: "error"``.
    """
    state = request.app.state
    indexes_loaded = getattr(state, "retriever", None) is not None

    session_factory = getattr(state, "db_session_factory", None)
    if session_factory is None:
        db_status = "disabled"
    else:
        try:
            db_status = await asyncio.wait_for(
                asyncio.to_thread(ping_db, session_factory), HEALTH_DB_TIMEOUT_SECONDS
            )
        except TimeoutError:
            logger.warning("Health check: database ping timed out.")
            db_status = "error"

    if not indexes_loaded:
        status = "starting"
    elif db_status == "error":
        status = "degraded"
    else:
        status = "ok"
    return JSONResponse(
        status_code=200 if indexes_loaded else 503,
        content={
            "status": status,
            "commit": current_commit(),
            "indexes_loaded": indexes_loaded,
            "db": db_status,
            "retriever": retriever_summary(state),
            "memory_mb": process_memory_mb(),
        },
    )


@dataclass(frozen=True)
class Caller:
    """Who is asking, as vouched for by the Next.js server (see verify_api_key).

    identifier is the Supabase user id for signed-in users and the client IP for
    guests. is_admin comes from X-User-Role: admin, which the Next.js server
    only sets for verified ADMIN_EMAILS; guests can never be admins.
    """

    identifier: str
    is_guest: bool
    is_admin: bool


def resolve_caller(
    request: Request, x_user_id: str | None, x_forwarded_for: str | None, x_user_role: str | None
) -> Caller:
    client_ip = request.client.host if request.client else "unknown"
    if x_forwarded_for and x_forwarded_for != "unknown-ip":
        client_ip = x_forwarded_for.split(",")[0].strip()
    user_id = (x_user_id or "").strip()
    is_guest = not user_id
    return Caller(
        identifier=client_ip if is_guest else user_id,
        is_guest=is_guest,
        is_admin=not is_guest and (x_user_role or "").strip().lower() == "admin",
    )


class UsageResponse(BaseModel):
    usage: Usage | None = Field(description="None when there's no database, so no limits are enforced.")


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary]


@app.get("/api/v1/usage", response_model=UsageResponse, dependencies=[Depends(verify_api_key), Depends(old_account_link)])
@limiter.limit("60/minute")
async def usage(
    request: Request,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_forwarded_for: str | None = Header(default="", alias="X-Forwarded-For"),
    x_user_role: str | None = Header(default="", alias="X-User-Role"),
    db=Depends(get_db),
) -> UsageResponse:
    """How many questions the caller has left (for the remaining-questions
    indicator). Same counting as the /api/v1/query limit check."""
    if db is None:
        return UsageResponse(usage=None)
    caller = resolve_caller(request, x_user_id, x_forwarded_for, x_user_role)
    try:
        return UsageResponse(
            usage=get_usage(db, caller.identifier, is_guest=caller.is_guest, is_admin=caller.is_admin)
        )
    except SQLAlchemyError:
        rollback_quietly(db)
        logger.exception("Failed to read usage")
        return UsageResponse(usage=None)


@app.get(
    "/api/v1/conversations",
    response_model=ConversationListResponse,
    dependencies=[Depends(verify_api_key), Depends(old_account_link)],
)
@limiter.limit("60/minute")
async def conversations(
    request: Request,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    db=Depends(get_db),
) -> ConversationListResponse:
    """The signed-in user's saved chats, most recently active first. Guests
    (and deployments without a database) get an empty list."""
    user_id = (x_user_id or "").strip()
    if db is None or not user_id:
        return ConversationListResponse(conversations=[])
    try:
        return ConversationListResponse(conversations=list_conversations(db, user_id))
    except SQLAlchemyError as exc:
        rollback_quietly(db)
        logger.exception("Failed to list conversations")
        raise HTTPException(status_code=503, detail="Chat history is unavailable right now.") from exc


@app.get(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationDetail,
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit("60/minute")
async def conversation(
    request: Request,
    conversation_id: str,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    db=Depends(get_db),
) -> ConversationDetail:
    """One of the signed-in user's saved chats with all its messages. 404 if
    it doesn't exist or belongs to someone else (indistinguishable on purpose)."""
    user_id = (x_user_id or "").strip()
    if db is None or not user_id:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    try:
        detail = get_conversation(db, user_id, conversation_id)
    except SQLAlchemyError as exc:
        rollback_quietly(db)
        logger.exception("Failed to load conversation")
        raise HTTPException(status_code=503, detail="Chat history is unavailable right now.") from exc
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return detail


@app.delete(
    "/api/v1/conversations/{conversation_id}",
    status_code=204,
    dependencies=[Depends(verify_api_key)],
)
@limiter.limit("60/minute")
async def remove_conversation(
    request: Request,
    conversation_id: str,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    db=Depends(get_db),
) -> Response:
    """Delete one of the signed-in user's saved chats. 404 if it doesn't exist
    or belongs to someone else. Question counts are unaffected: they come from
    user_query_logs, not from saved chats."""
    user_id = (x_user_id or "").strip()
    if db is None or not user_id:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    try:
        deleted = delete_conversation(db, user_id, conversation_id)
    except SQLAlchemyError as exc:
        rollback_quietly(db)
        logger.exception("Failed to delete conversation")
        raise HTTPException(status_code=503, detail="Chat history is unavailable right now.") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return Response(status_code=204)


ANSWER_FAILED_DETAIL = "Failed to generate an answer. Please try again shortly."
# When OpenAI itself can't serve us: out of credit (insufficient_quota),
# rate limited, or down. Sent as a 503 (or a stream error event); the
# question isn't counted against the user's limit.
ASSISTANT_UNAVAILABLE_DETAIL = "The assistant is temporarily unavailable, please try again later."


def openai_unavailable(exc: BaseException | None) -> openai.APIStatusError | None:
    """The OpenAI 429 (rate limit or insufficient_quota) or 5xx response that
    exc is, or was raised from; None for any other failure."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, openai.APIStatusError) and (exc.status_code == 429 or exc.status_code >= 500):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def log_openai_unavailable(step: str, error: openai.APIStatusError) -> None:
    """ERROR level, so Render's failure emails catch it."""
    logger.error("OpenAI unavailable during %s: %s %s (%s); told the user to try again later.",
                 step, error.status_code, error.code or "", type(error).__name__, exc_info=error)


# No passages at all: the same reply the model gives when they don't cover it.
NO_MATERIAL_ANSWER = NOT_FOUND


@dataclass
class PreparedAnswer:
    """What to answer with: either a fixed reply, or messages to send the model."""

    intent: str
    sources: list[str]
    llm_messages: list | None = None
    fixed_answer: str | None = None
    links: list[SourceLink] = field(default_factory=list)
    # Milliseconds spent in each step before answering, for logs and evals.
    timings: dict[str, float] = field(default_factory=dict)
    # The numbered passages the model was given ([1] is documents[0]).
    documents: list[Document] = field(default_factory=list)


@dataclass
class FinalAnswer:
    """The answer as shown and saved: references and claims checked, and only the sources it used."""

    answer: str
    sources: list[str]
    links: list[SourceLink]
    corrections: list[Correction] = field(default_factory=list)
    claims: ClaimCheck | None = None
    escalated: list[str] = field(default_factory=list)  # the confusable pairs that sent it to the larger model

    @property
    def verified(self) -> bool:
        return bool(self.claims and self.claims.verified)

    @property
    def check_failed(self) -> bool:
        return bool(self.claims and self.claims.failed)


# Shown when the model names no passages (no USED line): the first few sources.
FALLBACK_SOURCES = 3


async def finalize_answer(raw: str, prepared: PreparedAnswer, claim_model, escalation_model=None) -> FinalAnswer:
    """From the model's full output to the answer users see.

    1. The USED line says which numbered passages the answer drew on.
    2. Every scripture reference is checked against the passages given
       (citations.check_references): corrected or removed if they don't
       support it, each change logged. A passage that supports a reference
       counts as used even if the model didn't list it. Summing-up and
       interpretive wording is taken out (answer_rules.remove_interpretation).
    3. Every claim is checked against the used passages (claims.check_claims,
       one call to claim_model, or to escalation_model when the answer mentions
       both of two easily confused things): unsupported ones are rewritten or
       removed, and mostly unsupported answers become the "couldn't find this" reply.
    4. Only the used passages' sources are shown (and saved); with none
       named, the first FALLBACK_SOURCES. A "couldn't find this" reply shows none.
    """
    text, used = split_used(raw)
    documents = prepared.documents
    if not documents:
        return FinalAnswer(text, prepared.sources, prepared.links)
    if declined(text):
        return FinalAnswer(text, [], [])
    check = check_references(text, [d.page_content for d in documents])
    for correction in check.corrections:
        logger.info("Corrected reference %r -> %r: %s", correction.original, correction.replacement or "(removed)",
                    correction.reason)
    chosen = {n - 1 for n in used or [] if 1 <= n <= len(documents)} | check.supporting
    shown = [d for i, d in enumerate(documents) if i in chosen] if chosen else []
    if shown:
        sources, links = collect_unique_sources(shown), collect_unique_links(shown)
    else:
        shown = documents
        sources = collect_unique_sources(documents)[:FALLBACK_SOURCES]
        links = collect_unique_links(documents)[:FALLBACK_SOURCES]
    # With each passage's source name, so "Gospel Topics explains..." can be checked too.
    labelled = [f"{source_link_for(describe_source(d), d.metadata.get('title'), d.metadata.get('url')).label}\n"
                f"{d.page_content}" for d in shown]
    text, removals = remove_interpretation(check.answer)
    corrections = check.corrections + [Correction(r.original, r.replacement, "interpretive wording")
                                       for r in removals]
    pairs = confusable_pairs_in(text)
    escalate = bool(pairs) and escalation_model is not None
    checker = escalation_model if escalate else claim_model
    logger.info("Claim check: %s%s.", getattr(checker, "model_name", None) or "model",
                f" (escalated: the answer mentions {'; '.join(pairs)})" if escalate
                else f" (watching: {'; '.join(pairs)})" if pairs else "")
    claims = await check_claims(text, labelled, checker,
                                suggestion=links[0].label if links else None,
                                timeout=ESCALATED_CHECK_TIMEOUT_SECONDS if escalate else None,
                                watch=pairs)
    if claims.declined:
        return FinalAnswer(claims.answer, [], [], corrections, claims, pairs if escalate else [])
    return FinalAnswer(claims.answer, sources, links, corrections, claims, pairs if escalate else [])


def admit_question(payload: QueryRequest, caller: Caller, db) -> SearchNotice | None:
    """The length check, then whether the caller gets an AI answer.

    Returns why they get a passage search instead (out of answers, or the AI
    budget is used up), or None for an AI answer. Raises HTTPException for an
    over-long question, or a database outage with RATE_LIMIT_FAIL_CLOSED.
    """
    # Before the limit check, so an over-long question doesn't use one up.
    if len(payload.messages[-1].content) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=400, detail=QUESTION_TOO_LONG_DETAIL)
    if db is None:
        return None
    try:
        usage = get_usage(db, caller.identifier, is_guest=caller.is_guest, is_admin=caller.is_admin)
        if usage.remaining == 0:
            return SearchNotice(reason="guest_limit" if usage.is_guest else "user_limit", resets_at=usage.reset_at)
        budget = budget_status(db)
        if budget.reached:
            logger.warning("AI budget reached (%s: $%.4f today, $%.4f this month); answering with passages.",
                           budget.reached, budget.spent_today, budget.spent_month)
            return SearchNotice(reason=f"{budget.reached}_budget", resets_at=budget.resets_at)
    except SQLAlchemyError:
        # A database outage shouldn't take the whole Q&A service down
        # with it, so by default the question is answered unmetered
        # (fail-open). RATE_LIMIT_FAIL_CLOSED=true refuses it instead.
        logger.exception("Rate-limit or budget check failed for %s", "guest" if caller.is_guest else "user")
        rollback_quietly(db)
        if rate_limit_fail_closed():
            raise HTTPException(status_code=503, detail=RATE_LIMIT_UNAVAILABLE_DETAIL)
    return None


# Passage search mode: how many passages, and how much of each, to show.
SEARCH_PASSAGES = 5
EXCERPT_CHARS = 300
# What a passage search is saved as in a signed-in user's chat history.
SEARCH_ENTRY_TEXT = "Passage search (no AI answer)."
SEARCH_FAILED_DETAIL = "Failed to search the document indexes. Please try again shortly."


# How a sentence or a list entry ends; a one-line paragraph ending any other
# way is a heading ("Living by Faith", "Overview", "Church History Topics,
# Emma Hale Smith"). Closing quotes after the stop count too.
_ENDS_LIKE_A_SENTENCE = re.compile(r"[.?!…:;][\"'”’)\]]*\s*$")


HEADING_MAX_CHARS = 120


def is_heading(paragraph: str) -> bool:
    """A short one-line paragraph that doesn't end like a sentence: a title,
    a section heading, a passage's "Collection, Title — Section" header, or
    a "See also" line. Longer ones are text cut off at a passage's end."""
    text = paragraph.strip()
    return "\n" not in text and len(text) <= HEADING_MAX_CHARS and not _ENDS_LIKE_A_SENTENCE.search(text)


# A footnote number left in a passage's text after a sentence ends: "…things
# not seen.” 1 Alma made…" or "…endureth all things.” 3" at the end. A number
# that starts a scripture reference ("1 John 4:8", "2 Ne. 2:25") is kept: the
# word after it is followed by a chapter number.
_FOOTNOTE_NUMBER = re.compile(r"([.?!][”\"’]?)\s?\d{1,3}(?=\s+[A-Z“\"](?!\S*\s+\d)|\s*$)")


def strip_footnote_numbers(text: str) -> str:
    return _FOOTNOTE_NUMBER.sub(r"\1", text).rstrip()


def excerpt(passage: str, limit: int = EXCERPT_CHARS) -> str:
    """The start of a passage's text, without its title, headings and
    Source/Scriptures lines (they'd run into the first sentence: "Living by
    Faith Faith is much more…"), cut at a word."""
    lines = [line for line in passage.splitlines()
             if not line.lstrip().startswith(("#", "Scriptures:", "Source:"))]
    paragraphs = [p for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
    body = [p for p in paragraphs if not is_heading(p)] or paragraphs  # a heading-only passage keeps its text
    flat = strip_footnote_numbers(" ".join(" ".join(body).split()))
    if len(flat) <= limit:
        return flat
    return flat[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def passage_cards(documents: list[Document], limit: int = SEARCH_PASSAGES) -> list[PassageCard]:
    """The first `limit` passages from different pages or sections, as cards."""
    cards: list[PassageCard] = []
    seen = set()
    for document in documents:
        source = describe_source(document)
        if source in seen:
            continue
        seen.add(source)
        link = source_link_for(source, document.metadata.get("title"), document.metadata.get("url"))
        collection, _, title = link.label.partition(": ")
        cards.append(PassageCard(id=source, label=collection, title=title or collection,
                                 excerpt=excerpt(document.page_content), url=link.url))
        if len(cards) == limit:
            break
    return cards


async def search_passages(question: str, retriever: Retriever, caller: Caller) -> list[PassageCard]:
    """Passage search: retrieval only (one embedding + BM25), no model call."""
    try:
        with spending("search", caller.identifier, caller.is_admin):
            documents = await retriever.ainvoke(strip_leading_small_talk(question))
    except Exception as exc:
        if unavailable := openai_unavailable(exc):
            log_openai_unavailable("passage search", unavailable)
            raise HTTPException(status_code=503, detail=ASSISTANT_UNAVAILABLE_DETAIL) from exc
        logger.error("Passage search failed for question=%r", question, exc_info=exc)
        raise HTTPException(status_code=502, detail=SEARCH_FAILED_DETAIL) from exc
    return passage_cards(list(documents))


def record_search(db, caller: Caller, payload: QueryRequest, cards: list[PassageCard],
                  notice: SearchNotice) -> QueryResponse:
    """A passage search: not counted as a question, saved to a signed-in user's
    history as a "search" entry, returned with their allowance."""
    conversation_id = usage = None
    if db is not None:
        if not caller.is_guest:
            try:
                conversation_id = save_turn(
                    db, caller.identifier, payload.conversation_id, payload.messages[-1].content,
                    SEARCH_ENTRY_TEXT, [card.model_dump() for card in cards], kind="search",
                )
            except SQLAlchemyError:
                rollback_quietly(db)
                logger.exception("Failed to save the passage search")
        try:
            usage = get_usage(db, caller.identifier, is_guest=caller.is_guest, is_admin=caller.is_admin)
        except SQLAlchemyError:
            rollback_quietly(db)
            logger.exception("Failed to read usage after a passage search")
    logger.info("Passage search (%s): %d passages.", notice.reason, len(cards))
    return QueryResponse(answer="", mode="search", passages=cards, notice=notice,
                         conversation_id=conversation_id, usage=usage)


def first_question(payload: QueryRequest) -> bool:
    """The answer cache is for a conversation's first question only."""
    return len(payload.messages) == 1


def cached_answer(db, payload: QueryRequest) -> CachedAnswer | None:
    if db is None or not first_question(payload):
        return None
    try:
        return answer_cache.find(db, strip_leading_small_talk(payload.messages[-1].content))
    except SQLAlchemyError:
        rollback_quietly(db)
        logger.exception("Answer cache lookup failed")
        return None


def remember_answer(db, payload: QueryRequest, final: FinalAnswer) -> None:
    """Cache a verified answer to a first question. Never raises."""
    if db is None or not first_question(payload) or not final.verified:
        return
    try:
        answer_cache.store(db, strip_leading_small_talk(payload.messages[-1].content), final.answer,
                           final.sources, [link.model_dump() for link in final.links])
    except SQLAlchemyError:
        rollback_quietly(db)
        logger.exception("Failed to cache the answer")


def record_cached(db, caller: Caller, payload: QueryRequest, cached: CachedAnswer) -> QueryResponse:
    """A cached answer: counted as a question like any answer, at no AI cost."""
    logger.info("Answer cache hit for %r: no AI cost.", payload.messages[-1].content)
    response = record_answer(db, caller, payload, cached.answer, list(cached.sources),
                             [SourceLink(**link) for link in cached.source_links], verified=True)
    response.cached = True
    return response


async def no_ai_answer(db, caller: Caller, payload: QueryRequest, retriever: Retriever,
                       notice: SearchNotice | None) -> QueryResponse | None:
    """The response when the caller doesn't get a fresh AI answer, else None.

    Out of answers: a passage search. Otherwise a cached answer to the same
    first question (free, so even when the budget is used up), or a passage
    search when the budget is used up.
    """
    question = payload.messages[-1].content
    if notice is not None and notice.reason in ("guest_limit", "user_limit"):
        return record_search(db, caller, payload, await search_passages(question, retriever, caller), notice)
    if cached := cached_answer(db, payload):
        return record_cached(db, caller, payload, cached)
    if notice is not None:
        return record_search(db, caller, payload, await search_passages(question, retriever, caller), notice)
    return None


async def prepare_answer(
    question: str,
    history: list[Message],
    retriever: Retriever,
    chat_model: ChatOpenAI,
) -> PreparedAnswer:
    """Everything up to generating the answer: route, retrieve, build the prompt.

    Routing (route_question) only calls the model when there's earlier
    conversation. While it does, the question is already being searched as
    asked; if it turns out to be a new topic that search is used, otherwise
    (a follow-up) the standalone question is searched instead. Either way
    retrieval no longer waits for the router when it doesn't have to.
    Raises HTTPException(502) if retrieval fails.
    """
    started = time.perf_counter()
    timings: dict[str, float] = {}
    trimmed_history = trim_history(history)

    speculative: asyncio.Task | None = None
    as_asked = strip_leading_small_talk(question)
    if trimmed_history and not is_pure_small_talk(question):
        speculative = asyncio.create_task(retriever.ainvoke(as_asked))
        # If it's cancelled or unused, don't let an exception go unobserved.
        speculative.add_done_callback(lambda task: task.cancelled() or task.exception())

    route = await route_question(question, trimmed_history, chat_model)
    timings["route_ms"] = (time.perf_counter() - started) * 1000

    if route.intent == "CHITCHAT":
        if speculative:
            speculative.cancel()
        # No retrieval and no citations: just reply in kind.
        return PreparedAnswer(
            intent=route.intent,
            sources=[],
            llm_messages=[
                SystemMessage(content=CHITCHAT_SYSTEM_PROMPT),
                *(to_langchain_message(m) for m in trimmed_history),
                HumanMessage(content=question),
            ],
            timings=timings,
        )

    waited_from = time.perf_counter()
    try:
        if speculative and route.query == as_asked:
            documents = await speculative
        else:
            if speculative:
                speculative.cancel()
            documents = await retriever.ainvoke(route.query)
    except Exception as exc:
        if unavailable := openai_unavailable(exc):  # the question's embedding
            log_openai_unavailable("retrieval", unavailable)
            raise HTTPException(status_code=503, detail=ASSISTANT_UNAVAILABLE_DETAIL) from exc
        logger.error("Retrieval failed for question=%r", question, exc_info=exc)
        raise HTTPException(
            status_code=502,
            detail="Failed to search the document indexes. Please try again shortly.",
        ) from exc
    timings["retrieval_wait_ms"] = (time.perf_counter() - waited_from) * 1000
    timings["prepare_ms"] = (time.perf_counter() - started) * 1000
    logger.info(
        "Prepared %s in %.0f ms (routing %.0f ms, then waited %.0f ms for retrieval)",
        route.intent, timings["prepare_ms"], timings["route_ms"], timings["retrieval_wait_ms"],
    )

    if not documents:
        # No relevant material found: don't let the model improvise.
        return PreparedAnswer(intent=route.intent, sources=[], fixed_answer=NO_MATERIAL_ANSWER, timings=timings)

    # The labels here are for the model only; the system prompt tells it
    # never to refer to "passages" or "context" in its answer.
    user_prompt = (
        f"Reference passages:\n{format_context(documents)}\n\n"
        f"Question: {question}\n\n"
        "Answer from these passages only, citing them naturally by name (not by number). "
        "Cite scripture references only as these passages give them. Then, on a last line "
        f"of its own, write {USED_MARKER} and the numbers of the passages you drew on, "
        f"e.g. {USED_MARKER} [1], [3]"
    )
    return PreparedAnswer(
        intent=route.intent,
        sources=collect_unique_sources(documents),
        links=collect_unique_links(documents),
        llm_messages=[
            SystemMessage(content=SYSTEM_PROMPT),
            *(to_langchain_message(m) for m in trimmed_history),
            HumanMessage(content=user_prompt),
        ],
        timings=timings,
        documents=list(documents),
    )


def log_query(db, caller: Caller) -> None:
    """Count one question against the caller's allowance. Never raises."""
    if db is None:
        return
    try:
        db.add(UserQueryLog(
            user_identifier=caller.identifier,
            is_guest=caller.is_guest,
            is_admin=caller.is_admin,
        ))
        db.commit()
    except Exception as log_exc:
        rollback_quietly(db)
        logger.error("Failed to insert UserQueryLog", exc_info=log_exc)


def record_answer(
    db, caller: Caller, payload: QueryRequest, answer: str, sources: list[str],
    links: list[SourceLink] | None = None, verified: bool = False, check_failed: bool = False,
) -> QueryResponse:
    """Log the query, save the turn to the user's history, and build the
    response with their updated allowance. DB failures are logged, never
    raised: the user already has their answer."""
    conversation_id = None
    usage = None
    log_query(db, caller)
    if db is not None:
        if not caller.is_guest:
            try:
                conversation_id = save_turn(
                    db, caller.identifier, payload.conversation_id,
                    payload.messages[-1].content, answer, links or sources, verified=verified,
                )
            except SQLAlchemyError:
                rollback_quietly(db)
                logger.exception("Failed to save the chat turn")
        try:
            usage = get_usage(db, caller.identifier, is_guest=caller.is_guest, is_admin=caller.is_admin)
        except SQLAlchemyError:
            rollback_quietly(db)
            logger.exception("Failed to read usage after answering")
    return QueryResponse(
        answer=answer, sources=sources, source_links=links or [], conversation_id=conversation_id, usage=usage,
        verified=verified, check_failed=check_failed,
    )


@app.post(
    "/api/v1/query",
    response_model=QueryResponse,
    dependencies=[Depends(verify_api_key), Depends(old_account_link)],
)
@limiter.limit("10/minute")
async def query(
    request: Request,
    payload: QueryRequest,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_forwarded_for: str | None = Header(default="", alias="X-Forwarded-For"),
    x_user_role: str | None = Header(default="", alias="X-User-Role"),
    retriever: Retriever = Depends(get_retriever),
    chat_model: ChatOpenAI = Depends(get_chat_model),
    claim_model: ChatOpenAI = Depends(get_claim_model),
    escalation_model: ChatOpenAI | None = Depends(get_escalation_model),
    db = Depends(get_db),
) -> QueryResponse:
    """Answer a doctrinal question, grounded in the scraped LDS source texts,
    while remembering the rest of the conversation. The whole answer comes
    back at once; /api/v1/query/stream sends it as it's written.

    Requires a valid X-API-Key header (see verify_api_key) and is capped at
    10 requests/minute per client IP (see the `limiter` set up above).

    X-User-Role: admin skips the daily question limit. It's only honoured
    because verify_api_key has already passed: the key lives on the Next.js
    server, which sets the header itself after checking the signed-in user's
    verified emails against ADMIN_EMAILS, and never forwards one from the
    browser. Guests can't be admins.
    """
    caller = resolve_caller(request, x_user_id, x_forwarded_for, x_user_role)
    notice = admit_question(payload, caller, db)
    if (instead := await no_ai_answer(db, caller, payload, retriever, notice)) is not None:
        return instead

    question = payload.messages[-1].content
    with spending("answer", caller.identifier, caller.is_admin):
        prepared = await prepare_answer(question, payload.messages[:-1], retriever, chat_model)
        if prepared.fixed_answer is not None:
            return record_answer(db, caller, payload, prepared.fixed_answer, prepared.sources, prepared.links)

        try:
            response = await chat_model.ainvoke(prepared.llm_messages)
        except Exception as exc:
            if unavailable := openai_unavailable(exc):
                log_openai_unavailable("chat completion", unavailable)
                raise HTTPException(status_code=503, detail=ASSISTANT_UNAVAILABLE_DETAIL) from exc
            logger.error("Chat completion failed for question=%r", question, exc_info=exc)
            raise HTTPException(status_code=502, detail=ANSWER_FAILED_DETAIL) from exc
        final = await finalize_answer(str(response.content), prepared, claim_model, escalation_model)
    remember_answer(db, payload, final)
    return record_answer(db, caller, payload, final.answer, final.sources, final.links, final.verified,
                         final.check_failed)


class AdminUsage(BaseModel):
    """GET /admin/usage: the AI budget and what used it (UTC days and months)."""

    today_usd: float
    month_usd: float
    daily_budget_usd: float
    monthly_budget_usd: float
    budget_reached: str | None = Field(description='"daily", "monthly", or None while AI answers are on')
    answers_today: int
    answers_month: int
    searches_today: int
    searches_month: int
    avg_usd_per_answer: float | None = Field(description="this month: answer spend / answers (cached ones cost $0)")
    avg_usd_per_search: float | None
    month_usd_by_purpose: dict[str, float]
    day_resets_at: datetime
    month_resets_at: datetime
    days_until_month_reset: int


def admin_usage_report(db, now: datetime | None = None) -> AdminUsage:
    """Raises SQLAlchemyError if the database fails."""
    now = now or datetime.now(UTC)
    budget = budget_status(db, now)
    today, month = day_start(now), month_start(now)

    def answers(since):
        return db.query(UserQueryLog).filter(UserQueryLog.created_at >= since).count()

    def searches(since):
        return db.query(AiCostLog).filter(AiCostLog.created_at >= since, AiCostLog.purpose == "search",
                                          AiCostLog.kind == "embedding").count()

    by_purpose = {purpose: round(float(usd), 6) for purpose, usd in db.query(
        AiCostLog.purpose, func.sum(AiCostLog.usd)).filter(AiCostLog.created_at >= month).group_by(AiCostLog.purpose)}
    answers_month, searches_month = answers(month), searches(month)
    return AdminUsage(
        today_usd=round(budget.spent_today, 6), month_usd=round(budget.spent_month, 6),
        daily_budget_usd=budget.daily_limit, monthly_budget_usd=budget.monthly_limit,
        budget_reached=budget.reached,
        answers_today=answers(today), answers_month=answers_month,
        searches_today=searches(today), searches_month=searches_month,
        avg_usd_per_answer=round(by_purpose.get("answer", 0.0) / answers_month, 6) if answers_month else None,
        avg_usd_per_search=round(by_purpose.get("search", 0.0) / searches_month, 8) if searches_month else None,
        month_usd_by_purpose=by_purpose,
        day_resets_at=budget.day_resets_at, month_resets_at=budget.month_resets_at,
        days_until_month_reset=(budget.month_resets_at.date() - now.astimezone(UTC).date()).days,
    )


@app.get("/admin/usage", response_model=AdminUsage, dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def admin_usage(
    request: Request,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_forwarded_for: str | None = Header(default="", alias="X-Forwarded-For"),
    x_user_role: str | None = Header(default="", alias="X-User-Role"),
    db=Depends(get_db),
) -> AdminUsage:
    """Today's and this month's AI spend against the budget (budget.py), the
    questions answered and passage searches, and when the budget resets.
    Admins only: APP_API_KEY plus X-User-Role: admin with a user id."""
    caller = resolve_caller(request, x_user_id, x_forwarded_for, x_user_role)
    if not caller.is_admin:
        raise HTTPException(status_code=403, detail="Admins only.")
    if db is None:
        raise HTTPException(status_code=409, detail="No database: costs aren't logged.")
    try:
        return admin_usage_report(db)
    except SQLAlchemyError as exc:
        rollback_quietly(db)
        raise HTTPException(status_code=503, detail="Usage is unavailable right now.") from exc


@app.post("/admin/reindex", status_code=202, dependencies=[Depends(verify_api_key)])
@limiter.limit("6/minute")
async def admin_reindex(
    request: Request,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_forwarded_for: str | None = Header(default="", alias="X-Forwarded-For"),
    x_user_role: str | None = Header(default="", alias="X-User-Role"),
) -> dict:
    """Rebuild pgvector_bm25's in-memory keyword index from the store, in the
    background (queries keep using the current index until it's swapped).
    Admins only: APP_API_KEY plus X-User-Role: admin with a user id.
    scripts/ingest.py calls this after a run. /health shows when it finished
    (retriever.keyword_index.refreshed_at)."""
    caller = resolve_caller(request, x_user_id, x_forwarded_for, x_user_role)
    if not caller.is_admin:
        raise HTTPException(status_code=403, detail="Admins only.")
    refresher: KeywordIndexRefresher | None = getattr(request.app.state, "keyword_refresher", None)
    if refresher is None:
        raise HTTPException(
            status_code=409,
            detail=f"RETRIEVER_BACKEND={getattr(request.app.state, 'retriever_backend', None)} "
            "has no in-memory keyword index to rebuild.",
        )
    started = refresher.start_rebuild()
    logger.info("Keyword index rebuild requested by an admin (%s).", "started" if started else "already running")
    return {
        "status": "started" if started else "already running",
        "chunks": (index_chunk_counts(request.app.state.retriever) or {}).get("vector"),
    }


# While the answer is being prepared (routing + retrieval) the stream sends an
# SSE comment this often, and once straight away, so the Vercel function and
# any proxy see bytes immediately and never wait on a silent connection.
STREAM_KEEPALIVE_SECONDS = 5.0
SSE_KEEPALIVE = ": keep-alive\n\n"


def sse_event(event: str, data: dict) -> str:
    """One server-sent event: `event: <name>` plus a JSON `data:` line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunk_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    # Some models stream a list of content parts.
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


@app.post("/api/v1/query/stream", dependencies=[Depends(verify_api_key), Depends(old_account_link)])
@limiter.limit("10/minute")
async def query_stream(
    request: Request,
    payload: QueryRequest,
    x_user_id: str | None = Header(default="", alias="X-User-Id"),
    x_forwarded_for: str | None = Header(default="", alias="X-Forwarded-For"),
    x_user_role: str | None = Header(default="", alias="X-User-Role"),
    retriever: Retriever = Depends(get_retriever),
    chat_model: ChatOpenAI = Depends(get_chat_model),
    claim_model: ChatOpenAI = Depends(get_claim_model),
    escalation_model: ChatOpenAI | None = Depends(get_escalation_model),
    # scope="request" keeps the session open until the stream has finished,
    # so the turn can be saved after the last token.
    db = Depends(get_db, scope="request"),
):
    """Same as /api/v1/query, but the answer streams as server-sent events:

        event: token  data: {"text": "..."}       one per chunk of the answer
        event: done   data: <QueryResponse JSON>  the final answer (references and claims
                                                  checked), the sources it used, whether it's
                                                  verified, conversation_id, usage
        event: error  data: {"detail": "..."}     generation failed mid-answer

    Refusals (bad key, too long, out of questions) come back as ordinary
    JSON errors before any streaming starts. After that the response starts
    at once with an SSE comment (": keep-alive", repeated every few seconds
    while routing and retrieval run), so the first byte never waits for the
    answer; a retrieval failure then arrives as an error event.

    The turn is logged and saved only after the answer is complete. If the
    client stops the stream early, the question still counts (the model was
    used) but nothing is saved to history.
    """
    started = time.perf_counter()
    caller = resolve_caller(request, x_user_id, x_forwarded_for, x_user_role)
    notice = admit_question(payload, caller, db)
    # Passage searches and cached answers come back whole, as plain JSON.
    if (instead := await no_ai_answer(db, caller, payload, retriever, notice)) is not None:
        return instead

    question = payload.messages[-1].content

    async def events():
        # This generator runs in the request's own task, so the spending
        # context (costs.py) set here covers everything below.
        costs.set_spending("answer", caller.identifier, caller.is_admin)
        yield SSE_KEEPALIVE
        preparing = asyncio.create_task(prepare_answer(question, payload.messages[:-1], retriever, chat_model))
        try:
            while True:
                done, _ = await asyncio.wait({preparing}, timeout=STREAM_KEEPALIVE_SECONDS)
                if done:
                    break
                yield SSE_KEEPALIVE
            prepared = preparing.result()
        except HTTPException as exc:
            yield sse_event("error", {"detail": exc.detail})
            return
        except Exception:
            logger.exception("Preparing the answer failed for question=%r", question)
            yield sse_event("error", {"detail": ANSWER_FAILED_DETAIL})
            return
        finally:
            # The client went away while we were preparing.
            if not preparing.done():
                preparing.cancel()

        if prepared.fixed_answer is not None:
            yield sse_event("token", {"text": prepared.fixed_answer})
            response = record_answer(db, caller, payload, prepared.fixed_answer, prepared.sources, prepared.links)
            yield sse_event("done", response.model_dump(mode="json"))
            return

        parts: list[str] = []
        # The model's last line names the passages it used; it's read from
        # the full text afterwards and never shown while streaming.
        visible = UsedMarkerFilter()
        finished = failed = False
        try:
            async for chunk in chat_model.astream(prepared.llm_messages):
                text = _chunk_text(chunk)
                if text:
                    if not parts:
                        logger.info(
                            "First token after %.0f ms (%s)", (time.perf_counter() - started) * 1000, prepared.intent
                        )
                    parts.append(text)
                    shown = visible.feed(text)
                    if shown:
                        yield sse_event("token", {"text": shown})
            rest = visible.finish()
            if rest:
                yield sse_event("token", {"text": rest})
            finished = True
        except Exception as exc:
            failed = True
            if unavailable := openai_unavailable(exc):
                log_openai_unavailable("streaming chat completion", unavailable)
                yield sse_event("error", {"detail": ASSISTANT_UNAVAILABLE_DETAIL})
                return
            logger.exception("Streaming chat completion failed for question=%r", question)
            yield sse_event("error", {"detail": ANSWER_FAILED_DETAIL})
            return
        finally:
            # Stopped by the client (disconnect cancels the stream): the model
            # was used, so count it, but don't save a half answer to history.
            # A failed answer isn't counted, same as the non-streaming endpoint.
            if not finished and not failed and parts:
                log_query(db, caller)

        final = await finalize_answer("".join(parts), prepared, claim_model, escalation_model)
        remember_answer(db, payload, final)
        response = record_answer(db, caller, payload, final.answer, final.sources, final.links, final.verified,
                                 final.check_failed)
        yield sse_event("done", response.model_dump(mode="json"))

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Don't let proxies buffer the stream.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
