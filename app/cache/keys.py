"""Redis key builders for sessions, rate limits, RAG cache, budgets, and idempotency.

Keeping all key formats in one file makes key naming consistent and easy
to inspect across modules.
"""

import hashlib


def session_messages_key(session_id: str) -> str:
    """Build the Redis list key for short-term session messages."""
    return f"session:{session_id}:msgs"


def rate_limit_key(user_external_id: str) -> str:
    """Build the Redis sorted-set key for per-user rate limiting."""
    return f"rl:{user_external_id}"


def rag_cache_key(query: str) -> str:
    """Build the Redis cache key for a normalized retrieval query."""
    normalized = " ".join(query.strip().lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"rag:{digest}"


def budget_key(user_external_id: str, date_str: str) -> str:
    """Build the Redis counter key for a user's daily token usage."""
    return f"budget:{user_external_id}:{date_str}"


def idempotency_response_key(key: str) -> str:
    """Build the Redis key holding a cached idempotent response JSON."""
    return f"idem:{key}"


def idempotency_lock_key(key: str) -> str:
    """Build the Redis lock key used while an idempotent request is in flight."""
    return f"idem_lock:{key}"
