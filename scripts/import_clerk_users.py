"""One-time: remember each old Clerk account by its verified emails' fingerprints.

After the move to Supabase Auth, a user's first sign-in with the same verified
email moves their old chats and usage to their new account
(src/backend/legacy_accounts.py). This script prepares that: it lists the
Clerk instance's users (Clerk's Backend API, with CLERK_SECRET_KEY) and
stores, per user, the SHA-256 of each VERIFIED email address in
legacy_accounts. Emails themselves are never stored or printed, and neither
are user ids: the output is counts only.

Run it while the Clerk instance still exists (before deleting it in Clerk's
dashboard). Re-running adds only what's missing.

Usage:
    uv run python scripts/import_clerk_users.py --dry-run   # count, write nothing
    uv run python scripts/import_clerk_users.py

Reads CLERK_SECRET_KEY from the environment, else from src/frontend/.env;
DATABASE_URL from the environment or .env.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import httpx
from dotenv import dotenv_values, load_dotenv
from sqlalchemy import func, select, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.backend.database import (
    Base,
    ChatConversation,
    LegacyAccount,
    UserQueryLog,
    get_session_factory,
)

CLERK_USERS_URL = "https://api.clerk.com/v1/users"
PAGE = 100


def clerk_secret_key() -> str:
    key = os.getenv("CLERK_SECRET_KEY") or dotenv_values(PROJECT_ROOT / "src" / "frontend" / ".env").get("CLERK_SECRET_KEY")
    if not key:
        sys.exit("CLERK_SECRET_KEY isn't set (environment or src/frontend/.env).")
    return key


def fingerprint(email: str) -> str:
    """The same as the Next.js server's: SHA-256 of the trimmed, lowercased email."""
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


def clerk_users(secret_key: str) -> list[dict]:
    users, offset = [], 0
    with httpx.Client(timeout=30, headers={"Authorization": f"Bearer {secret_key}"}) as client:
        while True:
            response = client.get(CLERK_USERS_URL, params={"limit": PAGE, "offset": offset, "order_by": "created_at"})
            response.raise_for_status()
            page = response.json()
            users += page
            if len(page) < PAGE:
                return users
            offset += PAGE


def verified_emails(user: dict) -> set[str]:
    return {
        address["email_address"].strip().lower()
        for address in user.get("email_addresses") or []
        if (address.get("verification") or {}).get("status") == "verified" and address.get("email_address")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="count only; write nothing")
    args = parser.parse_args()

    users = clerk_users(clerk_secret_key())
    wanted = {(user["id"], fingerprint(email)) for user in users for email in verified_emails(user)}
    without_verified = sum(1 for user in users if not verified_emails(user))

    session_factory = get_session_factory()
    if session_factory is None:
        sys.exit("DATABASE_URL isn't set.")
    engine = session_factory.kw["bind"]
    if not args.dry_run:
        # Only the new table, before any reads: ALTER TABLE on the app's
        # other tables would wait on their readers (the live backend, or this
        # script's own open transaction). The backend creates it the same way.
        Base.metadata.create_all(bind=engine, tables=[LegacyAccount.__table__])
        if engine.dialect.name == "postgresql":
            with engine.begin() as connection:
                connection.execute(text("SET LOCAL lock_timeout = '10s'"))
                connection.execute(text("ALTER TABLE public.legacy_accounts ENABLE ROW LEVEL SECURITY"))
    with session_factory() as db:
        with_data = set(db.scalars(select(ChatConversation.user_id).distinct())) | set(
            db.scalars(select(UserQueryLog.user_identifier).where(UserQueryLog.is_guest.is_(False)).distinct())
        )
        user_ids = {user["id"] for user in users}
        print(f"Clerk users: {len(users)} ({without_verified} without a verified email)")
        print(f"Verified emails to remember: {len(wanted)}")
        print(f"Clerk users with chats or usage here: {len(user_ids & with_data)}")
        print(f"Signed-in ids with data here that Clerk doesn't know (test data): {len(with_data - user_ids)}")
        if args.dry_run:
            print("Dry run: nothing written.")
            return

        existing = {(row.old_user_id, row.email_sha256) for row in db.scalars(select(LegacyAccount))}
        new = wanted - existing
        db.add_all(LegacyAccount(old_user_id=old_id, email_sha256=sha) for old_id, sha in new)
        db.commit()
        total = db.scalar(select(func.count()).select_from(LegacyAccount))
        print(f"Added {len(new)} fingerprints; legacy_accounts now has {total} rows.")


if __name__ == "__main__":
    main()
