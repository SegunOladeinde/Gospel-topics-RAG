"""The app's own AI budget, from the costs logged in ai_cost_logs (costs.py).

- MONTHLY_AI_BUDGET_USD (default 3.00): everything counts, evals and
  ingestion included, since it's all on the same OpenAI bill.
- DAILY_AI_BUDGET_USD (default 0.10): what the app spends answering and
  searching (admins included); evals and ingestion are left out so a test run
  doesn't use up the day's answers for everyone.

Days and months are UTC. When either is reached, questions get a passage
search instead of an AI answer until it resets.
"""

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.backend.database import AiCostLog

logger = logging.getLogger(__name__)

DEFAULT_MONTHLY_USD = 3.00
DEFAULT_DAILY_USD = 0.10
# Not part of the app's daily traffic.
OFFLINE_PURPOSES = ("eval", "ingestion")


def _usd_setting(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return max(float(raw), 0.0) if raw else default
    except ValueError:
        logger.warning("%s=%r isn't a number; using %.2f.", name, raw, default)
        return default


def monthly_budget() -> float:
    return _usd_setting("MONTHLY_AI_BUDGET_USD", DEFAULT_MONTHLY_USD)


def daily_budget() -> float:
    return _usd_setting("DAILY_AI_BUDGET_USD", DEFAULT_DAILY_USD)


def day_start(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def month_start(now: datetime) -> datetime:
    return day_start(now).replace(day=1)


def next_month(now: datetime) -> datetime:
    start = month_start(now)
    return start.replace(year=start.year + 1, month=1) if start.month == 12 else start.replace(month=start.month + 1)


@dataclass
class BudgetStatus:
    spent_today: float
    spent_month: float
    daily_limit: float
    monthly_limit: float
    day_resets_at: datetime
    month_resets_at: datetime

    @property
    def reached(self) -> str | None:
        """"monthly", "daily", or None while AI answers are available."""
        if self.spent_month >= self.monthly_limit:
            return "monthly"
        if self.spent_today >= self.daily_limit:
            return "daily"
        return None

    @property
    def resets_at(self) -> datetime | None:
        return {"monthly": self.month_resets_at, "daily": self.day_resets_at}.get(self.reached)


def budget_status(db: Session, now: datetime | None = None) -> BudgetStatus:
    """Today's and this month's spend. Raises SQLAlchemyError if the DB fails."""
    now = now or datetime.now(timezone.utc)
    today, month = day_start(now), month_start(now)
    spent_month, spent_today = db.query(
        func.coalesce(func.sum(AiCostLog.usd), 0.0),
        func.coalesce(func.sum(AiCostLog.usd).filter(
            AiCostLog.created_at >= today, AiCostLog.purpose.notin_(OFFLINE_PURPOSES)), 0.0),
    ).filter(AiCostLog.created_at >= month).one()
    return BudgetStatus(
        spent_today=float(spent_today), spent_month=float(spent_month),
        daily_limit=daily_budget(), monthly_limit=monthly_budget(),
        day_resets_at=today + timedelta(days=1), month_resets_at=next_month(now),
    )
