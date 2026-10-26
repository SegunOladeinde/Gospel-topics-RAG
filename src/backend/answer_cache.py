"""Verified answers to first questions, reused for the same question at no AI cost.

Only a conversation's first question is cached or looked up: a follow-up's
meaning depends on what came before. Questions match after normalising
(opening pleasantries dropped, case, spacing and end punctuation ignored), and
only answers whose claims were all verified are kept, for CACHE_DAYS.
"""

import hashlib
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from src.backend.database import CachedAnswer

CACHE_DAYS = 7


def normalise(question: str) -> str:
    text = " ".join(question.lower().split())
    return re.sub(r"^[\W_]+|[\W_]+$", "", text)


def cache_key(question: str) -> str:
    return hashlib.sha256(normalise(question).encode("utf-8")).hexdigest()


def find(db: Session, question: str, now: datetime | None = None) -> CachedAnswer | None:
    """The cached answer for this question, if one was saved in the last CACHE_DAYS."""
    now = now or datetime.now(timezone.utc)
    cached = db.get(CachedAnswer, cache_key(question))
    if cached is None:
        return None
    saved = cached.created_at if cached.created_at.tzinfo else cached.created_at.replace(tzinfo=timezone.utc)
    return cached if now - saved <= timedelta(days=CACHE_DAYS) else None


def store(db: Session, question: str, answer: str, sources: list[str], source_links: list[dict]) -> None:
    """Save (or refresh) the answer for this question. Raises SQLAlchemyError if the DB fails."""
    key = cache_key(question)
    existing = db.get(CachedAnswer, key)
    if existing is not None:
        db.delete(existing)
        db.flush()
    db.add(CachedAnswer(key=key, question=normalise(question), answer=answer, sources=sources,
                        source_links=source_links, created_at=datetime.now(timezone.utc)))
    db.commit()
