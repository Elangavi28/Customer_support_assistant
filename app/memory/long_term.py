"""Long-term user memory helpers with key normalization and user isolation.

Facts are stored per user and deduplicated by normalized_key so repeated
mentions update the same memory row instead of creating duplicates.
"""

import re
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Memory
from app.db.repository import (
    delete_memory_for_user,
    list_memories_for_user,
    upsert_memory,
)


def normalize_memory_key(text: str) -> str:
    """Normalize a fact or key string for deduplication."""
    lowered = text.strip().lower()
    collapsed = re.sub(r"[^a-z0-9\s]", "", lowered)
    return " ".join(collapsed.split())[:250]


def save_fact(
    db: Session,
    user_id: int,
    fact: str,
    normalized_key: str | None = None,
    source_session_id: str | None = None,
) -> Memory:
    """Save or update a long-term fact for user_id, deduplicating by normalized_key."""
    cleaned_fact = fact.strip()
    key = normalize_memory_key(normalized_key or cleaned_fact)
    return upsert_memory(
        db=db,
        user_id=user_id,
        fact=cleaned_fact,
        normalized_key=key,
        source_session_id=source_session_id,
    )


def list_facts(db: Session, user_id: int, limit: int | None = None) -> list[Memory]:
    """List long-term facts for user_id, capped by limit."""
    cap = limit if limit is not None else settings.max_memories_in_prompt
    return list_memories_for_user(db=db, user_id=user_id, limit=cap)


def delete_fact(db: Session, user_id: int, memory_id: int) -> bool:
    """Delete a memory owned by user_id."""
    return delete_memory_for_user(db=db, user_id=user_id, memory_id=memory_id)
