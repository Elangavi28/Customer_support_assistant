"""Tests for sliding-window rate limiting with Redis and in-process fallback."""

import pytest

from app.cache.redis_client import reset_redis_client, set_redis_client
from app.errors import RateLimited
from app.guardrails.rate_limit import check_rate_limit, reset_in_process_rate_limits


def test_rate_limit_enforced_with_fakeredis(fake_redis):
    """Requests within limit pass; exceeding limit raises RateLimited."""
    for idx in range(3):
        check_rate_limit("user_rl_1", limit_per_min=3, now_ts=1000.0 + idx)

    with pytest.raises(RateLimited):
        check_rate_limit("user_rl_1", limit_per_min=3, now_ts=1003.0)

    # After 60 seconds, the sliding window allows new requests.
    check_rate_limit("user_rl_1", limit_per_min=3, now_ts=1065.0)


def test_rate_limit_in_process_fallback_when_redis_down():
    """Rate limiter still enforces limits when Redis is unreachable."""
    set_redis_client(None)
    reset_in_process_rate_limits()
    try:
        check_rate_limit("user_rl_2", limit_per_min=2, now_ts=2000.0)
        check_rate_limit("user_rl_2", limit_per_min=2, now_ts=2001.0)
        with pytest.raises(RateLimited):
            check_rate_limit("user_rl_2", limit_per_min=2, now_ts=2002.0)
    finally:
        reset_redis_client()
        reset_in_process_rate_limits()
