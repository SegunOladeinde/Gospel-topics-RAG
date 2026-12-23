"""Tests for src/backend/claims.py and the claim check in finalize_answer().

The checker model is faked: it returns the verdicts each test gives.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import src.backend.main as backend
from src.backend.claims import (
    NOT_FOUND,
    Verdicts,
    check_claims,
    declined,
    not_found_reply,
    split_sentences,
)

PASSAGES = ["Emma Hale Smith married Joseph Smith in 1827. She was the first president of the Relief Society."]


class FakeChecker:
    """A chat model whose structured output is the given verdicts (or raises / hangs)."""

    def __init__(self, verdicts=None, error=None, delay=0.0):
        self.verdicts, self.error, self.delay, self.calls = verdicts, error, delay, []

    def with_structured_output(self, schema, include_raw=False):
        assert schema is Verdicts and include_raw
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        raw = SimpleNamespace(usage_metadata={"input_tokens": 900, "output_tokens": 60})
        return {"parsed": Verdicts(sentences=self.verdicts), "raw": raw, "parsing_error": None}


def verdicts(*items):
    return [{"n": n, "v": v, "fix": fix} for n, v, fix in items]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_sentences_are_split_without_cutting_references_or_lines():
    text = 'Nephi got the plates (1 Ne. 5:10–13). He left around 600 B.C. with his family.\n- A "quoted line." Then more!'
    assert [text[s:e] for s, e in split_sentences(text)] == [
        "Nephi got the plates (1 Ne. 5:10–13).", "He left around 600 B.C. with his family.",
        '- A "quoted line."', "Then more!",
    ]


def test_initials_in_a_name_dont_end_a_sentence():
    text = "Elder Jeffrey R. Holland taught this. Joseph F. Smith agreed."
    assert [text[s:e] for s, e in split_sentences(text)] == [
        "Elder Jeffrey R. Holland taught this.", "Joseph F. Smith agreed."]


@pytest.mark.anyio
async def test_supported_answer_is_verified_and_unchanged():
    answer = "Emma married Joseph Smith in 1827. She led the Relief Society. Keep praying about it!"
    checker = FakeChecker(verdicts((1, "S", ""), (2, "S", ""), (3, "N", "")))
    check = await check_claims(answer, PASSAGES, checker)
    assert check.answer == answer and check.verified
    assert (check.supported, check.unsupported, check.input_tokens, check.output_tokens) == (2, 0, 900, 60)
    prompt = checker.calls[0][1][1]
    assert "[P1]\nEmma Hale Smith" in prompt and "3. Keep praying about it!" in prompt


@pytest.mark.anyio
async def test_unsupported_claims_are_rewritten_or_removed_and_logged(caplog):
    answer = "Emma married Joseph in 1827. She was born in 1810. She wrote many hymns. She led the Relief Society."
    checker = FakeChecker(verdicts((1, "S", ""), (2, "U", ""), (3, "U", "She was involved with hymns."),
                                   (4, "S", "")))
    with caplog.at_level(logging.INFO):
        check = await check_claims(answer, PASSAGES, checker)
    assert check.answer == "Emma married Joseph in 1827. She was involved with hymns. She led the Relief Society."
    assert not check.verified and not check.declined
    assert [(c.sentence, c.replacement) for c in check.changes] == [
        ("She was born in 1810.", ""), ("She wrote many hymns.", "She was involved with hymns.")]
    assert "Unsupported claim removed: 'She was born in 1810.'" in caplog.text


@pytest.mark.anyio
async def test_mostly_unsupported_answer_becomes_the_not_found_reply():
    answer = "Lagos has 15 million people. It is in Nigeria. Emma married Joseph."
    check = await check_claims(answer, PASSAGES, FakeChecker(verdicts((1, "U", ""), (2, "U", ""), (3, "S", ""))),
                               suggestion="Church History Topics: Emma Hale Smith")
    assert check.declined and not check.verified
    assert check.answer == f"{NOT_FOUND} You could try asking about Church History Topics: Emma Hale Smith instead."


@pytest.mark.anyio
async def test_answer_kept_when_its_unsupported_claims_have_supported_rewrites():
    # bom-brother-of-jared: two of three sentences went beyond the passages,
    # but both could be narrowed to what they say, so it isn't a decline.
    answer = "The brother of Jared saw the Lord when He touched the stones. He asked the Lord to touch them. " \
             "It was a vision of Him."
    checker = FakeChecker(verdicts((1, "U", "The brother of Jared saw the Lord."), (2, "S", ""),
                                   (3, "U", "He received a vision of the Lord.")))
    check = await check_claims(answer, PASSAGES, checker, suggestion="Topical Guide: Stone")
    assert not check.declined and not check.verified
    assert check.answer == "The brother of Jared saw the Lord. He asked the Lord to touch them. " \
                           "He received a vision of the Lord."


@pytest.mark.anyio
async def test_answer_with_nothing_supported_as_written_is_still_declined():
    answer = "Lagos has 15 million people. It is the largest city in Nigeria."
    checker = FakeChecker(verdicts((1, "U", "Lagos is mentioned."), (2, "U", "")))
    check = await check_claims(answer, PASSAGES, checker)
    assert check.declined and check.answer == NOT_FOUND


@pytest.mark.anyio
async def test_a_failed_or_slow_check_leaves_the_answer_unverified(monkeypatch):
    answer = "Emma married Joseph in 1827."
    failed = await check_claims(answer, PASSAGES, FakeChecker(error=RuntimeError("down")))
    assert failed.answer == answer and not failed.checked and not failed.verified
    monkeypatch.setattr("src.backend.claims.CHECK_TIMEOUT_SECONDS", 0.01)
    slow = await check_claims(answer, PASSAGES, FakeChecker(verdicts((1, "S", "")), delay=1))
    assert slow.answer == answer and not slow.checked


@pytest.mark.anyio
async def test_not_found_replies_are_not_checked():
    checker = FakeChecker(verdicts())
    check = await check_claims(not_found_reply("Tithing"), PASSAGES, checker)
    assert declined(check.answer) and not checker.calls and not check.verified


@pytest.mark.anyio
async def test_finalize_shows_no_sources_for_a_not_found_reply_and_checks_the_used_passages():
    docs = [Document(page_content=text, metadata={"source": "church_history_topics", "topic": slug})
            for text, slug in ((PASSAGES[0], "emma-hale-smith"), ("Liberty Jail.", "liberty-jail"))]
    prepared = backend.PreparedAnswer(intent="RAG_NEW_TOPIC", sources=[], documents=docs)

    not_found = await backend.finalize_answer(f"{NOT_FOUND} Try asking about Emma Smith.\nUSED: none",
                                              prepared, FakeChecker())
    assert not_found.sources == [] and not_found.links == [] and not not_found.verified

    checker = FakeChecker(verdicts((1, "S", "")))
    final = await backend.finalize_answer("Emma married Joseph Smith in 1827.\nUSED: [1]", prepared, checker)
    assert final.verified and final.sources == ["church_history_topics/emma-hale-smith"]
    assert "Liberty Jail" not in checker.calls[0][1][1]  # only the used passage is checked against


def test_verified_is_saved_and_returned_with_the_chat(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from src.backend.database import Base
    from src.backend.history import get_conversation, save_turn

    engine = create_engine(f"sqlite:///{tmp_path / 'chat.db'}")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as db:
        conversation_id = save_turn(db, "u1", None, "Who was Emma Smith?", "Emma married Joseph.", [], verified=True)
        db.commit()
        messages = get_conversation(db, "u1", conversation_id).messages
    assert [(m.role, m.verified) for m in messages] == [("user", False), ("assistant", True)]


def test_claim_check_model_defaults_to_gpt_4o_mini_and_can_be_set(monkeypatch):
    monkeypatch.delenv("CLAIM_CHECK_MODEL", raising=False)
    assert backend.claim_check_model() == "gpt-4o-mini"
    monkeypatch.setenv("CLAIM_CHECK_MODEL", " gpt-4o ")
    assert backend.claim_check_model() == "gpt-4o"
    monkeypatch.setenv("CLAIM_CHECK_MODEL", "")
    assert backend.claim_check_model() == "gpt-4o-mini"


def test_query_checks_claims_with_the_claim_model_not_the_chat_model(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage

    monkeypatch.setenv("APP_API_KEY", "test-key")
    doc = Document(page_content=PASSAGES[0], metadata={"source": "church_history_topics", "topic": "emma-hale-smith"})
    chat = MagicMock()
    chat.ainvoke = AsyncMock(return_value=AIMessage(content="Emma married Joseph Smith in 1827.\nUSED: [1]"))
    checker = FakeChecker(verdicts((1, "S", "")))
    with TestClient(backend.app) as client, \
         patch.object(backend, "route_question",
                      new=AsyncMock(return_value=backend.RouteDecision("RAG_NEW_TOPIC", "Who was Emma?"))), \
         patch.object(backend.app.state, "retriever") as retriever, \
         patch.object(backend.app.state, "chat_model", chat), \
         patch.object(backend.app.state, "claim_model", checker):
        retriever.ainvoke = AsyncMock(return_value=[doc])
        r = client.post("/api/v1/query", json={"messages": [{"role": "user", "content": "Who was Emma?"}]},
                        headers={"X-API-Key": "test-key"})
    assert r.status_code == 200 and r.json()["verified"] is True
    assert len(checker.calls) == 1
    chat.with_structured_output.assert_not_called()


@pytest.mark.anyio
async def test_the_checker_is_told_a_link_must_come_from_one_passage():
    checker = FakeChecker(verdicts((1, "S", "")))
    await check_claims("Emma married Joseph Smith in 1827.", PASSAGES, checker)
    system = checker.calls[0][0][1]
    assert "must be stated in ONE passage" in system and "dropping the link" in system


@pytest.mark.anyio
async def test_answers_mentioning_both_of_two_confusable_things_get_the_larger_checker(caplog):
    docs = [Document(page_content="Joseph used a seer stone. The interpreters were called the Urim and Thummim.",
                     metadata={"source": "church_history_topics", "topic": "seer-stones"})]
    prepared = backend.PreparedAnswer(intent="RAG_NEW_TOPIC", sources=[], documents=docs)
    small, large = FakeChecker(verdicts((1, "S", ""))), FakeChecker(verdicts((1, "S", "")))

    with caplog.at_level(logging.INFO):
        final = await backend.finalize_answer("The seer stone was the Urim and Thummim.\nUSED: [1]",
                                              prepared, small, large)
    assert (len(small.calls), len(large.calls)) == (0, 1)
    assert final.escalated == ["the seer stone / the Urim and Thummim"]
    assert "Claim check: " in caplog.text and "(escalated: the answer mentions the seer stone" in caplog.text

    final = await backend.finalize_answer("Joseph used a seer stone.\nUSED: [1]", prepared, small, large)
    assert (len(small.calls), len(large.calls), final.escalated) == (1, 1, [])
    # Without a larger model (the default), every answer gets the claim-check
    # model, told which pair to watch when it mentions both sides of one.
    final = await backend.finalize_answer("The seer stone was the Urim and Thummim.\nUSED: [1]", prepared, small, None)
    assert len(small.calls) == 2 and final.escalated == []
    assert "often confused: the seer stone / the Urim and Thummim" in small.calls[1][1][1]
    assert "often confused" not in small.calls[0][1][1]


@pytest.mark.anyio
async def test_interpretive_wording_is_taken_out_before_the_check():
    docs = [Document(page_content=PASSAGES[0], metadata={"source": "church_history_topics", "topic": "emma-hale-smith"})]
    prepared = backend.PreparedAnswer(intent="RAG_NEW_TOPIC", sources=[], documents=docs)
    checker = FakeChecker(verdicts((1, "S", "")))
    final = await backend.finalize_answer(
        "Emma married Joseph Smith in 1827, showing that love conquers all. In summary, Emma was devoted.\nUSED: [1]",
        prepared, checker)
    assert final.answer == "Emma married Joseph Smith in 1827."
    assert [(c.replacement, c.reason) for c in final.corrections] == [
        ("Emma married Joseph Smith in 1827.", "interpretive wording"), ("", "interpretive wording")]


def test_escalation_is_gpt_4o_by_default_and_can_be_turned_off(monkeypatch):
    monkeypatch.delenv("CLAIM_ESCALATION_MODEL", raising=False)
    monkeypatch.delenv("CLAIM_ESCALATION_ENABLED", raising=False)
    assert backend.claim_escalation_model() == "gpt-4o"
    monkeypatch.setenv("CLAIM_ESCALATION_MODEL", "gpt-4.1")
    assert backend.claim_escalation_model() == "gpt-4.1"
    monkeypatch.setenv("CLAIM_ESCALATION_ENABLED", "false")
    assert backend.claim_escalation_model() is None
    monkeypatch.setenv("CLAIM_ESCALATION_ENABLED", "true")
    monkeypatch.setenv("CLAIM_ESCALATION_MODEL", "off")
    assert backend.claim_escalation_model() is None


# The coffee/tea answer from the last eval (eval/branch_final.json, wow-coffee-tea):
# the check's fix for sentence 3 dropped "Additionally," and came back in
# lowercase without its source, so the answer read "...(Gospel Topics: Word of
# Wisdom). the Word of Wisdom encourages ...".
COFFEE_TEA = (
    "The Word of Wisdom teaches that coffee and tea are substances to be avoided. Specifically, it states that "
    "the Lord revealed certain harmful substances, including tea and coffee, which are not good for the human "
    "body (Gospel Topics: Word of Wisdom). Additionally, the Word of Wisdom encourages the use of wisdom and "
    "prayerful judgment in making choices that affect our health, which includes refraining from these drinks "
    "(Gospel Topics: Word of Wisdom (Study Guide))."
)


@pytest.mark.anyio
async def test_a_rewrite_starts_a_proper_sentence_and_keeps_its_source():
    fix = ("the Word of Wisdom encourages the use of wisdom and prayerful judgment in making choices that "
           "affect our health.")
    checker = FakeChecker(verdicts((1, "S", ""), (2, "S", ""), (3, "U", fix)))
    result = await check_claims(COFFEE_TEA, PASSAGES, checker)
    assert result.answer == (
        "The Word of Wisdom teaches that coffee and tea are substances to be avoided. Specifically, it states that "
        "the Lord revealed certain harmful substances, including tea and coffee, which are not good for the human "
        "body (Gospel Topics: Word of Wisdom). The Word of Wisdom encourages the use of wisdom and prayerful "
        "judgment in making choices that affect our health (Gospel Topics: Word of Wisdom (Study Guide))."
    )
    assert ". the " not in result.answer


@pytest.mark.anyio
async def test_a_rewrite_without_a_full_stop_doesnt_run_into_the_next_sentence():
    answer = "Emma married Joseph in 1827. She led the Relief Society, which changed everything. It met in Nauvoo."
    checker = FakeChecker(verdicts((1, "S", ""), (2, "U", "she was the first president of the Relief Society"),
                                   (3, "S", "")))
    result = await check_claims(answer, PASSAGES, checker)
    assert result.answer == ("Emma married Joseph in 1827. She was the first president of the Relief Society. "
                             "It met in Nauvoo.")


@pytest.mark.anyio
async def test_no_additionally_is_left_pointing_at_a_removed_sentence():
    answer = ("Emma married Joseph in 1827. She was born in Pennsylvania.\n\n"
              "She was the first Relief Society president. Additionally, she compiled a hymnbook.")
    checker = FakeChecker(verdicts((1, "S", ""), (2, "S", ""), (3, "U", ""), (4, "S", "")))
    result = await check_claims(answer, PASSAGES, checker)
    assert result.answer == ("Emma married Joseph in 1827. She was born in Pennsylvania.\n\n"
                             "She compiled a hymnbook.")
    # An "Additionally," after a kept sentence is fine where it is.
    kept = await check_claims(answer, PASSAGES, FakeChecker(verdicts((1, "S", ""), (2, "U", ""), (3, "S", ""),
                                                                    (4, "S", ""))))
    assert kept.answer.endswith("She was the first Relief Society president. Additionally, she compiled a hymnbook.")
