"""Tests for Redis key builders and graceful fallback when Redis is down."""

from app.cache.keys import budget_key, rag_cache_key, session_messages_key
from app.cache.redis_client import get_redis, reset_redis_client, set_redis_client


def test_redis_key_builders():
    """Key builders normalize RAG queries and format keys consistently."""
    assert session_messages_key("s1") == "session:s1:msgs"
    assert budget_key("u1", "2026-12-12") == "budget:u1:2026-12-12"
    assert rag_cache_key("  Shipping   Time ") == rag_cache_key("shipping time")


def test_get_redis_returns_none_when_down():
    """get_redis() returns None without raising when Redis is unavailable."""
    set_redis_client(None)
    try:
        assert get_redis() is None
    finally:
        reset_redis_client()


def test_get_redis_returns_fakeredis(fake_redis):
    """get_redis() returns the active Redis client when reachable."""
    client = get_redis()
    assert client is not None
    client.set("ping_key", "ok")
    assert client.get("ping_key") == "ok"
