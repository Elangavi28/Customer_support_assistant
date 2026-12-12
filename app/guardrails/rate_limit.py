"""Sliding-window rate limiter backed by Redis with an in-process fallback.

Tracks request timestamps per user over a 60-second window and raises
RateLimited when a user exceeds RATE_LIMIT_PER_MIN.
"""

from collections import defaultdict, deque
import logging
import time
import uuid

from app.cache.keys import rate_limit_key
from app.cache.redis_client import get_redis
from app.config import settings
from app.errors import RateLimited
from app.observability.tracing import trace

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 60
_IN_PROCESS_WINDOWS: dict[str, deque[float]] = defaultdict(deque)


def reset_in_process_rate_limits() -> None:
    """Clear the in-process fallback rate-limit state (for tests)."""
    _IN_PROCESS_WINDOWS.clear()


@trace("guardrail.rate_limit", run_type="chain")
def check_rate_limit(
    user_external_id: str,
    limit_per_min: int | None = None,
    now_ts: float | None = None,
) -> None:
    """Enforce per-user sliding-window rate limiting, raising RateLimited if exceeded."""
    limit = limit_per_min if limit_per_min is not None else settings.rate_limit_per_min
    now = now_ts if now_ts is not None else time.time()
    cutoff = now - _WINDOW_SECONDS

    redis_client = get_redis()
    if redis_client is not None:
        try:
            key = rate_limit_key(user_external_id)
            member = f"{now}:{uuid.uuid4().hex[:8]}"
            pipe = redis_client.pipeline()
            pipe.zremrangebyscore(key, 0, cutoff)
            pipe.zcard(key)
            pipe.zadd(key, {member: now})
            pipe.expire(key, _WINDOW_SECONDS + 5)
            results = pipe.execute()
            current_count = int(results[1])
            if current_count >= limit:
                redis_client.zrem(key, member)
                raise RateLimited(
                    f"Rate limit of {limit} requests per minute exceeded.",
                    retry_after=_WINDOW_SECONDS,
                )
            return
        except RateLimited:
            raise
        except Exception as exc:
            logger.warning("Redis rate limit failed (%s); using in-process fallback.", exc)

    bucket = _IN_PROCESS_WINDOWS[user_external_id]
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()
    if len(bucket) >= limit:
        raise RateLimited(
            f"Rate limit of {limit} requests per minute exceeded.",
            retry_after=_WINDOW_SECONDS,
        )
    bucket.append(now)
