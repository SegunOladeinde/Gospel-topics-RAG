"""Moving users' data from their old (Clerk) accounts to their new ones.

Chats, usage counts and cost logs are keyed by the sign-in service's user
id. When sign-in moved from Clerk to Supabase Auth, every user got a new id.
scripts/import_clerk_users.py stored, for each old account, a SHA-256
fingerprint of each of its verified emails (legacy_accounts). The Next.js
server sends the fingerprint of the signed-in user's verified email in
X-User-Email-Sha256, trusted like X-User-Id only behind APP_API_KEY. The
first time a fingerprint matches, the old account's rows are given the new
id, in one transaction, and the fingerprint is erased.
"""

import logging
import re
from datetime import UTC, datetime

from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError

from src.backend.database import (
    AiCostLog,
    ChatConversation,
    LegacyAccount,
    UserQueryLog,
)

logger = logging.getLogger(__name__)

EMAIL_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# Users already checked by this process: one query per user per restart.
_checked: set[str] = set()


def link_old_account(db, user_id: str, email_sha256: str | None) -> int:
    """Move the old account(s) with this verified email's fingerprint to
    user_id. Returns how many rows moved (0 if there was nothing to move).

    Claiming the row and moving the data happen in one transaction, and the
    claim is a single UPDATE ... WHERE linked_user_id IS NULL, so two requests
    at once can't both move it: the second waits on the row, then finds it
    already claimed.
    """
    user_id = (user_id or "").strip()
    email_sha256 = (email_sha256 or "").strip().lower()
    if db is None or not user_id or not EMAIL_SHA256.match(email_sha256) or user_id in _checked:
        return 0
    now = datetime.now(UTC)
    try:
        claimed = set(db.execute(
            update(LegacyAccount)
            .where(LegacyAccount.email_sha256 == email_sha256, LegacyAccount.linked_user_id.is_(None))
            .values(linked_user_id=user_id, linked_at=now, email_sha256=None)
            .returning(LegacyAccount.old_user_id)
        ).scalars()) - {user_id}
        moved = 0
        if claimed:
            # The old accounts' other emails are done with too.
            db.execute(
                update(LegacyAccount)
                .where(LegacyAccount.old_user_id.in_(claimed), LegacyAccount.linked_user_id.is_(None))
                .values(linked_user_id=user_id, linked_at=now, email_sha256=None)
            )
            for column in (ChatConversation.user_id, UserQueryLog.user_identifier, AiCostLog.user_identifier):
                moved += db.execute(
                    update(column.class_).where(column.in_(claimed)).values({column.key: user_id})
                ).rowcount or 0
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not move an old account's data; will retry on the next request")
        return 0
    _checked.add(user_id)
    if claimed:
        logger.info("Moved %d rows from %d old account(s) to a new sign-in.", moved, len(claimed))
    return moved
