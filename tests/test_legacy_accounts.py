"""Moving a user's chats and usage from their old (Clerk) account to their new
Supabase one (src/backend/legacy_accounts.py), and the headers that trigger it.

In-memory SQLite via a get_db override, like test_history_and_usage.py.
"""

import hashlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend import legacy_accounts
from src.backend.database import (
    AiCostLog,
    Base,
    ChatConversation,
    LegacyAccount,
    UserQueryLog,
)
from src.backend.legacy_accounts import link_old_account
from src.backend.main import app, get_db

ENGINE = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Session = sessionmaker(autocommit=False, autoflush=False, bind=ENGINE)
VALID_KEY = "test-key"
OLD = "user_2abcClerk"
NEW = "5b1f-supabase-uuid"


def fingerprint(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


@pytest.fixture(autouse=True)
def tables():
    Base.metadata.create_all(bind=ENGINE)
    legacy_accounts._checked.clear()
    db = Session()
    db.add_all([
        LegacyAccount(old_user_id=OLD, email_sha256=fingerprint("me@example.com")),
        LegacyAccount(old_user_id=OLD, email_sha256=fingerprint("work@example.com")),
        ChatConversation(id="c1", user_id=OLD, title="Faith"),
        ChatConversation(id="c2", user_id="someone_else", title="Not mine"),
        UserQueryLog(user_identifier=OLD, is_guest=False),
        AiCostLog(purpose="answer", kind="chat", model="m", user_identifier=OLD),
    ])
    db.commit()
    db.close()
    yield
    Base.metadata.drop_all(bind=ENGINE)


def owners(db):
    return {c.id: c.user_id for c in db.scalars(select(ChatConversation))}


def test_first_sign_in_with_the_same_verified_email_moves_everything():
    db = Session()
    assert link_old_account(db, NEW, fingerprint("Me@Example.com")) == 3
    assert owners(db) == {"c1": NEW, "c2": "someone_else"}
    assert db.scalar(select(UserQueryLog.user_identifier)) == NEW  # today's questions still count
    assert db.scalar(select(AiCostLog.user_identifier)) == NEW
    rows = db.scalars(select(LegacyAccount)).all()
    assert {r.linked_user_id for r in rows} == {NEW}
    assert {r.email_sha256 for r in rows} == {None}  # the fingerprints are erased


def test_it_happens_once():
    db = Session()
    link_old_account(db, NEW, fingerprint("me@example.com"))
    legacy_accounts._checked.clear()
    # The old account's other email now finds nothing to claim.
    assert link_old_account(db, "another-new-id", fingerprint("work@example.com")) == 0
    assert owners(db)["c1"] == NEW


def test_a_different_email_moves_nothing():
    db = Session()
    assert link_old_account(db, NEW, fingerprint("stranger@example.com")) == 0
    assert owners(db)["c1"] == OLD


@pytest.mark.parametrize("bad", [None, "", "not-a-hash", "F" * 63, fingerprint("me@example.com") + "0"])
def test_anything_but_a_fingerprint_is_ignored(bad):
    db = Session()
    assert link_old_account(db, NEW, bad) == 0
    assert owners(db)["c1"] == OLD


def test_guests_never_link():
    db = Session()
    assert link_old_account(db, "", fingerprint("me@example.com")) == 0
    assert owners(db)["c1"] == OLD


def _override_get_db():
    session = Session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", VALID_KEY)
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_db, None)


def test_signing_in_moves_the_old_chats_into_the_sidebar(client):
    headers = {"X-API-Key": VALID_KEY, "X-User-Id": NEW, "X-User-Email-Sha256": fingerprint("me@example.com")}
    res = client.get("/api/v1/conversations", headers=headers)
    assert res.status_code == 200
    assert [c["id"] for c in res.json()["conversations"]] == ["c1"]


def test_spoofed_headers_without_the_api_key_move_nothing(client):
    # A browser calling the backend directly can't use these headers: no API key, no request.
    headers = {"X-User-Id": "attacker", "X-User-Email-Sha256": fingerprint("me@example.com")}
    assert client.get("/api/v1/usage", headers=headers).status_code == 401
    assert client.get("/api/v1/conversations", headers={**headers, "X-API-Key": "wrong"}).status_code == 401
    db = Session()
    assert owners(db)["c1"] == OLD
    assert db.scalar(select(LegacyAccount.linked_user_id)) is None


def test_a_fingerprint_without_a_user_id_is_a_guest_and_moves_nothing(client):
    headers = {"X-API-Key": VALID_KEY, "X-User-Email-Sha256": fingerprint("me@example.com")}
    assert client.get("/api/v1/usage", headers=headers).status_code == 200
    assert owners(Session())["c1"] == OLD
