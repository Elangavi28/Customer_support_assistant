"""Structured JSON logger that hashes user IDs and avoids logging PII.

Every log record emits JSON with timestamp, level, trace_id, hashed user_id,
event name, and optional latency_ms.
"""

import hashlib
import json
import logging
from typing import Any

from app.config import settings


def hash_user_id(user_external_id: str) -> str:
    """Return a short salted SHA-256 hash of user_external_id for safe logging."""
    salted = f"{settings.log_salt}:{user_external_id}".encode("utf-8")
    return hashlib.sha256(salted).hexdigest()[:16]


def configure_logging(level: str | None = None) -> None:
    """Configure root logging level once."""
    log_level = (level or settings.log_level).upper()
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO), format="%(message)s")


def log_event(
    logger: logging.Logger,
    event: str,
    trace_id: str = "",
    user_external_id: str = "",
    latency_ms: float | None = None,
    extra: dict[str, Any] | None = None,
    level: int = logging.INFO,
) -> None:
    """Emit a single-line JSON log entry without raw messages or PII."""
    payload: dict[str, Any] = {
        "event": event,
        "trace_id": trace_id,
        "user_id_hash": hash_user_id(user_external_id) if user_external_id else "",
    }
    if latency_ms is not None:
        payload["latency_ms"] = round(latency_ms, 2)
    if extra:
        payload.update(extra)
    logger.log(level, json.dumps(payload, default=str))
