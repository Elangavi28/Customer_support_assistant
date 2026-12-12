"""Redis connection helper that degrades gracefully when Redis is offline.

If Redis cannot be reached, get_redis() logs a warning and returns None so
callers can fall back to SQLite or in-process structures.
"""

import logging
import redis

from app.config import settings

logger = logging.getLogger(__name__)

_UNSET = object()
_override_client = _UNSET
_last_failure_ts = 0.0
_RETRY_COOLDOWN_SECONDS = 15.0


def set_redis_client(client) -> None:
    """Override the Redis client (pass None to simulate Redis being down)."""
    global _override_client
    _override_client = client


def reset_redis_client() -> None:
    """Clear any overridden Redis client."""
    global _override_client, _last_failure_ts
    _override_client = _UNSET
    _last_failure_ts = 0.0


def get_redis():
    """Return a connected Redis client, or None if Redis is unreachable."""
    global _last_failure_ts
    if _override_client is not _UNSET:
        return _override_client

    import time

    now = time.monotonic()
    if _last_failure_ts and (now - _last_failure_ts) < _RETRY_COOLDOWN_SECONDS:
        return None

    try:
        client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.25,
            socket_timeout=0.5,
        )
        client.ping()
        _last_failure_ts = 0.0
        return client
    except Exception as exc:
        _last_failure_ts = now
        logger.warning("Redis unavailable (%s); using fallback.", exc)
        return None
