"""Idempotency store and in-flight request lock backed by Redis with local fallback.

Prevents duplicate LLM calls and duplicate support tickets when a client
retries a POST /chat request with the same Idempotency-Key header.
"""

import json
import logging
import threading
import time
from typing import Any

from app.cache.keys import idempotency_lock_key, idempotency_response_key
from app.cache.redis_client import get_redis
from app.config import settings

logger = logging.getLogger(__name__)

LOCK_TTL_SECONDS = 60
_LOCAL_LOCK = threading.Lock()
_LOCAL_RESPONSES: dict[str, tuple[float, dict[str, Any]]] = {}
_LOCAL_INFLIGHT: dict[str, float] = {}


def reset_local_idempotency() -> None:
    """Clear in-process fallback idempotency state (for tests)."""
    with _LOCAL_LOCK:
        _LOCAL_RESPONSES.clear()
        _LOCAL_INFLIGHT.clear()


def get_cached_response(key: str) -> dict[str, Any] | None:
    """Return a previously stored response for key, or None if not found."""
    redis_client = get_redis()
    if redis_client is not None:
        try:
            raw = redis_client.get(idempotency_response_key(key))
            if raw:
                return json.loads(raw)
            return None
        except Exception as exc:
            logger.warning("Redis idempotency read failed (%s); using local fallback.", exc)

    now = time.time()
    with _LOCAL_LOCK:
        entry = _LOCAL_RESPONSES.get(key)
        if entry is None:
            return None
        expires_at, payload = entry
        if expires_at < now:
            _LOCAL_RESPONSES.pop(key, None)
            return None
        return payload


def acquire_idempotency_lock(key: str) -> bool:
    """Acquire an exclusive in-flight lock for key. Return False if already held."""
    redis_client = get_redis()
    if redis_client is not None:
        try:
            acquired = redis_client.set(
                idempotency_lock_key(key), "1", nx=True, ex=LOCK_TTL_SECONDS
            )
            return bool(acquired)
        except Exception as exc:
            logger.warning("Redis idempotency lock failed (%s); using local fallback.", exc)

    now = time.time()
    with _LOCAL_LOCK:
        expires_at = _LOCAL_INFLIGHT.get(key)
        if expires_at is not None and expires_at > now:
            return False
        _LOCAL_INFLIGHT[key] = now + LOCK_TTL_SECONDS
        return True


def store_idempotent_response(key: str, payload: dict[str, Any]) -> None:
    """Persist the completed response JSON under idem:{key}."""
    redis_client = get_redis()
    if redis_client is not None:
        try:
            redis_client.setex(
                idempotency_response_key(key),
                settings.idempotency_ttl_seconds,
                json.dumps(payload),
            )
            return
        except Exception as exc:
            logger.warning("Redis idempotency store failed (%s); using local fallback.", exc)

    with _LOCAL_LOCK:
        _LOCAL_RESPONSES[key] = (time.time() + settings.idempotency_ttl_seconds, payload)


def release_idempotency_lock(key: str) -> None:
    """Release the in-flight lock for key."""
    redis_client = get_redis()
    if redis_client is not None:
        try:
            redis_client.delete(idempotency_lock_key(key))
            return
        except Exception as exc:
            logger.warning("Redis idempotency unlock failed (%s); using local fallback.", exc)

    with _LOCAL_LOCK:
        _LOCAL_INFLIGHT.pop(key, None)
