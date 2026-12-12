"""Daily per-user token budget enforcement and cost estimation.

Checks Redis first (budget:{user}:{date}), falls back to the SQLite usage
table if Redis is unavailable, and updates both after each turn.
"""

import logging
from sqlalchemy.orm import Session

from app.cache.keys import budget_key
from app.cache.redis_client import get_redis
from app.config import PRICE_PER_1M_TOKENS, settings
from app.db.repository import add_daily_usage, get_daily_usage, get_today_date_str
from app.errors import BudgetExceeded

logger = logging.getLogger(__name__)

BUDGET_TTL_SECONDS = 2 * 86400  # 2 days


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from token counts and the configured price table."""
    prices = PRICE_PER_1M_TOKENS.get(model, {"input": 0.0, "output": 0.0})
    in_cost = (max(0, input_tokens) / 1_000_000.0) * prices["input"]
    out_cost = (max(0, output_tokens) / 1_000_000.0) * prices["output"]
    return round(in_cost + out_cost, 6)


def get_used_tokens_today(db: Session, user_external_id: str) -> int:
    """Return total tokens used today by user_external_id from Redis or DB."""
    day = get_today_date_str()
    redis_client = get_redis()
    if redis_client is not None:
        try:
            raw = redis_client.get(budget_key(user_external_id, day))
            if raw is not None:
                return int(raw)
        except Exception as exc:
            logger.warning("Redis budget read failed (%s); falling back to DB.", exc)

    usage = get_daily_usage(db, user_external_id, day)
    if usage is None:
        return 0
    return int(usage.input_tokens + usage.output_tokens)


def check_daily_budget(
    db: Session,
    user_external_id: str,
    cap: int | None = None,
) -> int:
    """Raise BudgetExceeded if the user is at or over their daily token cap."""
    daily_cap = cap if cap is not None else settings.daily_token_cap_per_user
    used = get_used_tokens_today(db, user_external_id)
    if used >= daily_cap:
        raise BudgetExceeded("Daily token cap reached. Please try again tomorrow.")
    return used


def record_token_usage(
    db: Session,
    user_external_id: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Update both SQLite usage and the Redis daily token counter."""
    est_cost = estimate_cost_usd(model, input_tokens, output_tokens)
    day = get_today_date_str()
    add_daily_usage(
        db=db,
        user_external_id=user_external_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        est_cost_usd=est_cost,
        date_str=day,
    )

    total_tokens = max(0, input_tokens + output_tokens)
    redis_client = get_redis()
    if redis_client is not None and total_tokens > 0:
        try:
            key = budget_key(user_external_id, day)
            pipe = redis_client.pipeline()
            pipe.incrby(key, total_tokens)
            pipe.expire(key, BUDGET_TTL_SECONDS)
            pipe.execute()
        except Exception as exc:
            logger.warning("Redis budget write failed (%s); DB usage recorded.", exc)

    return est_cost
