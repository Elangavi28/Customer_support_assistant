"""Short-term session memory backed by Redis with SQLite fallback.

Reads recent redacted messages from Redis first, falls back to SQLite on a
cache miss or Redis outage, and writes through to Redis on each new turn.
"""

import json
import logging
from sqlalchemy.orm import Session

from app.cache.keys import session_messages_key
from app.cache.redis_client import get_redis
from app.config import settings
from app.db.repository import get_recent_messages

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 86400  # 24 hours


def get_short_term_messages(
    db: Session,
    session_id: str,
    user_id: int,
    window: int | None = None,
) -> list[dict[str, str]]:
    """Return up to `window` recent redacted messages as {role, content} dicts."""
    limit = window if window is not None else settings.short_term_window
    key = session_messages_key(session_id)
    redis_client = get_redis()

    if redis_client is not None:
        try:
            raw_items = redis_client.lrange(key, -limit, -1)
            if raw_items:
                return [json.loads(item) for item in raw_items]
        except Exception as exc:
            logger.warning("Redis short-term read failed (%s); falling back to DB.", exc)

    rows = get_recent_messages(db, session_id=session_id, user_id=user_id, limit=limit)
    messages = [{"role": row.role, "content": row.content_redacted} for row in rows]

    if redis_client is not None and messages:
        try:
            pipe = redis_client.pipeline()
            pipe.delete(key)
            for msg in messages:
                pipe.rpush(key, json.dumps(msg))
            pipe.ltrim(key, -limit, -1)
            pipe.expire(key, SESSION_TTL_SECONDS)
            pipe.execute()
        except Exception as exc:
            logger.warning("Redis short-term backfill failed (%s); continuing.", exc)

    return messages


def append_short_term_turn(
    session_id: str,
    user_text_redacted: str,
    assistant_text_redacted: str,
    window: int | None = None,
) -> None:
    """Write a redacted user+assistant turn through to the Redis session list."""
    limit = window if window is not None else settings.short_term_window
    key = session_messages_key(session_id)
    redis_client = get_redis()
    if redis_client is None:
        return

    try:
        pipe = redis_client.pipeline()
        pipe.rpush(key, json.dumps({"role": "user", "content": user_text_redacted}))
        pipe.rpush(key, json.dumps({"role": "assistant", "content": assistant_text_redacted}))
        pipe.ltrim(key, -limit, -1)
        pipe.expire(key, SESSION_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:
        logger.warning("Redis short-term write-through failed (%s); continuing.", exc)
