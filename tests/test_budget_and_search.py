"""The AI budget (costs.py, budget.py), passage search mode, the answer cache,
the claim check's retry, and GET /admin/usage.

Same in-memory SQLite setup as tests/test_history_and_usage.py; every model
is faked, nothing calls OpenAI.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import src.backend.main as backend
from src.backend import answer_cache, costs
from src.backend.budget import budget_status
from src.backend.claims import Verdicts, check_claims
from src.backend.database import AiCostLog, Base, CachedAnswer, UserQueryLog
from src.backend.main import app, get_db

ENGINE = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Session = sessionmaker(autocommit=False, autoflush=False, bind=ENGINE)
VALID_KEY = "test-key"
NOW = datetime(2026, 10, 26, 15, 0, tzinfo=timezone.utc)
FAITH_DOC = Document(page_content="Faith is trust in Jesus Christ.",
                     metadata={"source": "topical_guide", "topic": "faith"})


@pytest.fixture(autouse=True)
def reset_tables():
    Base.metadata.create_all(bind=ENGINE)
    yield
    Base.metadata.drop_all(bind=ENGINE)
    costs.configure(None)


@pytest.fixture()
def db():
    session = Session()
    try:
        yield session
    finally:
        session.close()


def _override_get_db():
    session = Session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", VALID_KEY)
    for name in ("MONTHLY_AI_BUDGET_USD", "DAILY_AI_BUDGET_USD"):
        monkeypatch.delenv(name, raising=False)
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Checker:
    """A claim model whose check passes (or fails `fail` times first)."""

    def __init__(self, fail=0):
        self.fail, self.calls = fail, 0

    def with_structured_output(self, schema, include_raw=False):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.calls <= self.fail:
            raise TimeoutError("slow")
        raw = SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5})
        return {"parsed": Verdicts(sentences=[{"n": 1, "v": "S"}]), "raw": raw}


def _ask(client, question="What is faith?", *, user_id="", ip="", role="", history=(), chat=None, checker=None,
         search=None):
    headers = {"X-API-Key": VALID_KEY}
    if user_id:
        headers["X-User-Id"] = user_id
    if ip:
        headers["X-Forwarded-For"] = ip
    if role:
        headers["X-User-Role"] = role
    if chat is None:
        chat = MagicMock()
        chat.ainvoke = AsyncMock(return_value=AIMessage(content="Faith is trust in Jesus Christ.\nUSED: [1]"))
    with patch.object(backend, "route_question",
                      new=AsyncMock(return_value=backend.RouteDecision("RAG_NEW_TOPIC", question))), \
         patch.object(app.state, "retriever") as retriever, \
         patch.object(app.state, "chat_model", chat), \
         patch.object(app.state, "claim_model", checker or Checker()):
        retriever.ainvoke = search or AsyncMock(return_value=[FAITH_DOC])
        return client.post("/api/v1/query", headers=headers,
                           json={"messages": [*history, {"role": "user", "content": question}]})


def _spend(db, usd, purpose="answer", at=None):
    db.add(AiCostLog(purpose=purpose, kind="chat", model="gpt-4o-mini", usd=usd,
                     created_at=at or datetime.now(timezone.utc)))
    db.commit()


# --- costs.py ------------------------------------------------------------------

def test_prices_use_the_longest_matching_model_name():
    assert costs.estimate_usd("gpt-4o-mini-2024-07-18", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert costs.estimate_usd("gpt-4o-2024-08-06", 1_000_000, 0) == pytest.approx(2.50)
    assert costs.estimate_usd("text-embedding-3-small", 1_000_000) == pytest.approx(0.02)


def test_chat_calls_are_logged_with_what_they_were_for(db):
    costs.configure(Session, synchronous=True)
    message = AIMessage(content="hi", usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
                        response_metadata={"model_name": "gpt-4o-mini-2024-07-18"})
    with costs.spending("answer", "u1", is_admin=True):
        costs.CostCallback("gpt-4o-mini").on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
    row = db.query(AiCostLog).one()
    assert (row.purpose, row.kind, row.user_identifier, row.is_admin) == ("answer", "chat", "u1", True)
    assert (row.input_tokens, row.output_tokens) == (1000, 200)
    assert row.usd == pytest.approx((1000 * 0.15 + 200 * 0.60) / 1e6)


@pytest.mark.anyio
async def test_embeddings_are_logged_with_estimated_tokens(db):
    costs.configure(Session, synchronous=True)
    inner = MagicMock()
    inner.aembed_query = AsyncMock(return_value=[0.1])
    with costs.spending("search"):
        await costs.TrackedEmbeddings(inner, "text-embedding-3-small").aembed_query("x" * 40)
    row = db.query(AiCostLog).one()
    assert (row.purpose, row.kind, row.input_tokens) == ("search", "embedding", 11)


def test_a_failed_cost_write_never_raises(caplog):
    broken = MagicMock(side_effect=RuntimeError("db down"))
    costs.configure(broken, synchronous=True)
    with caplog.at_level(logging.WARNING):
        assert costs.record("chat", "gpt-4o-mini", 100, 10) > 0
    assert "Couldn't log an AI cost row" in caplog.text


# --- budget.py -----------------------------------------------------------------

def test_budget_counts_today_and_this_month(db, monkeypatch):
    monkeypatch.setenv("DAILY_AI_BUDGET_USD", "0.10")
    monkeypatch.setenv("MONTHLY_AI_BUDGET_USD", "3")
    _spend(db, 0.04, at=NOW - timedelta(hours=2))
    _spend(db, 0.50, purpose="eval", at=NOW - timedelta(hours=1))  # monthly only
    _spend(db, 1.00, at=NOW - timedelta(days=3))
    _spend(db, 9.00, at=datetime(2026, 9, 30, 23, 0, tzinfo=timezone.utc))  # last month
    status = budget_status(db, NOW)
    assert status.spent_today == pytest.approx(0.04)
    assert status.spent_month == pytest.approx(1.54)
    assert status.reached is None
    assert status.day_resets_at == datetime(2026, 10, 27, tzinfo=timezone.utc)
    assert status.month_resets_at == datetime(2026, 11, 1, tzinfo=timezone.utc)


def test_daily_then_monthly_budget_reached(db, monkeypatch):
    monkeypatch.setenv("DAILY_AI_BUDGET_USD", "0.10")
    _spend(db, 0.10, at=NOW)
    assert budget_status(db, NOW).reached == "daily"
    _spend(db, 2.95, at=NOW - timedelta(days=2))
    status = budget_status(db, NOW)
    assert status.reached == "monthly" and status.resets_at == datetime(2026, 11, 1, tzinfo=timezone.utc)


def test_december_resets_in_january(db):
    assert budget_status(db, datetime(2026, 12, 31, 23, tzinfo=timezone.utc)).month_resets_at == \
        datetime(2027, 1, 1, tzinfo=timezone.utc)


# --- passage search when the budget is used up ------------------------------------

def test_budget_reached_gives_a_passage_search_not_counted(client, db, monkeypatch):
    monkeypatch.setenv("DAILY_AI_BUDGET_USD", "0.10")
    _spend(db, 0.11)
    chat = MagicMock()
    chat.ainvoke = AsyncMock()
    body = _ask(client, user_id="b1", chat=chat).json()
    assert body["mode"] == "search" and body["notice"]["reason"] == "daily_budget"
    assert body["notice"]["resets_at"]
    assert body["passages"][0]["title"] == "Faith"
    chat.ainvoke.assert_not_called()
    assert db.query(UserQueryLog).filter_by(user_identifier="b1").count() == 0


def test_admins_are_held_to_the_budget_too(client, db, monkeypatch):
    monkeypatch.setenv("MONTHLY_AI_BUDGET_USD", "1")
    _spend(db, 1.0)
    body = _ask(client, user_id="admin1", role="admin").json()
    assert body["mode"] == "search" and body["notice"]["reason"] == "monthly_budget"


def test_passage_cards_are_distinct_short_and_linked():
    long_text = "## Heading\nScriptures: Alma 32\n" + "word " * 200
    docs = [Document(page_content=long_text, metadata={"source": "topical_guide", "topic": "faith"}),
            Document(page_content="Again.", metadata={"source": "topical_guide", "topic": "faith"}),
            *[Document(page_content=f"P{i}", metadata={"source": "bible_dictionary", "topic": f"t{i}"})
              for i in range(6)]]
    cards = backend.passage_cards(docs)
    assert len(cards) == 5
    assert cards[0].excerpt.startswith("word word") and cards[0].excerpt.endswith("…")
    assert len(cards[0].excerpt) <= backend.EXCERPT_CHARS + 1
    assert [c.id for c in cards[:2]] == ["topical_guide/faith", "bible_dictionary/t0"]


# --- answer cache ---------------------------------------------------------------

def test_a_verified_first_answer_is_reused_at_no_cost(client, db):
    first = _ask(client, "What is faith?", user_id="c1").json()
    assert first["verified"] is True and first["cached"] is False
    chat = MagicMock()
    chat.ainvoke = AsyncMock()
    again = _ask(client, "  what is FAITH  ", user_id="c2", chat=chat).json()
    assert again["cached"] is True and again["verified"] is True
    assert again["answer"] == first["answer"] and again["source_links"] == first["source_links"]
    chat.ainvoke.assert_not_called()
    assert db.query(UserQueryLog).filter_by(user_identifier="c2").count() == 1  # still an answer


def test_the_cache_serves_answers_even_when_the_budget_is_used_up(client, db, monkeypatch):
    _ask(client, "What is faith?", user_id="c3")
    monkeypatch.setenv("DAILY_AI_BUDGET_USD", "0.01")
    _spend(db, 0.02)
    assert _ask(client, "What is faith?", user_id="c4").json()["cached"] is True
    assert _ask(client, "What is hope?", user_id="c4").json()["mode"] == "search"


def test_follow_ups_and_unverified_answers_are_not_cached(client, db):
    history = [{"role": "user", "content": "Tell me about Alma."}, {"role": "assistant", "content": "Alma was..."}]
    _ask(client, "What is faith?", user_id="c5", history=history)
    _ask(client, "What is hope?", user_id="c5", checker=Checker(fail=2))
    assert db.query(CachedAnswer).count() == 0


def test_cached_answers_expire_after_seven_days(db):
    answer_cache.store(db, "What is faith?", "Faith is...", [], [])
    assert answer_cache.find(db, "what is faith", NOW.replace(year=2030)) is None
    assert answer_cache.find(db, "What is faith?") is not None


# --- claim check retry ----------------------------------------------------------

@pytest.mark.anyio
async def test_claim_check_is_retried_once():
    checker = Checker(fail=1)
    check = await check_claims("Faith is trust.", ["Faith is trust."], checker)
    assert checker.calls == 2 and check.verified and not check.failed


@pytest.mark.anyio
async def test_claim_check_failing_twice_is_shown_as_not_fully_verified(caplog):
    with caplog.at_level(logging.WARNING):
        check = await check_claims("Faith is trust.", ["Faith is trust."], Checker(fail=2))
    assert check.failed and not check.verified and check.answer == "Faith is trust."
    assert "answer shown as not fully verified" in caplog.text


def test_the_response_says_when_the_check_failed(client):
    body = _ask(client, user_id="r1", checker=Checker(fail=2)).json()
    assert body["check_failed"] is True and body["verified"] is False
    assert _ask(client, "What is hope?", user_id="r1").json()["check_failed"] is False


@pytest.mark.anyio
async def test_a_slow_check_times_out_and_is_retried(monkeypatch):
    monkeypatch.setattr("src.backend.claims.CHECK_TIMEOUT_SECONDS", 0.01)

    class Slow(Checker):
        async def ainvoke(self, messages):
            self.calls += 1
            await asyncio.sleep(1)

    slow = Slow()
    check = await check_claims("Faith is trust.", ["Faith is trust."], slow)
    assert slow.calls == 2 and check.failed


# --- GET /admin/usage -------------------------------------------------------------

def test_admin_usage_is_admins_only(client):
    r = client.get("/admin/usage", headers={"X-API-Key": VALID_KEY, "X-User-Id": "u9"})
    assert r.status_code == 403


def test_admin_usage_reports_spend_answers_and_searches(client, db, monkeypatch):
    monkeypatch.setenv("DAILY_AI_BUDGET_USD", "0.10")
    _spend(db, 0.002)
    _spend(db, 0.001)
    db.add(AiCostLog(purpose="search", kind="embedding", model="text-embedding-3-small", usd=0.0000002))
    db.add(UserQueryLog(user_identifier="u1", is_guest=False))
    db.add(UserQueryLog(user_identifier="u2", is_guest=False))
    db.commit()
    body = client.get("/admin/usage", headers={"X-API-Key": VALID_KEY, "X-User-Id": "a1",
                                                "X-User-Role": "admin"}).json()
    assert body["today_usd"] == pytest.approx(0.003, abs=1e-6)
    assert body["daily_budget_usd"] == 0.10 and body["monthly_budget_usd"] == 3.0
    assert body["answers_today"] == 2 and body["searches_today"] == 1
    assert body["avg_usd_per_answer"] == pytest.approx(0.0015)
    assert body["budget_reached"] is None
    assert body["days_until_month_reset"] >= 1
