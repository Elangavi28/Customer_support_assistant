"""SQLAlchemy ORM models for users, sessions, messages, memories, orders, tickets, and usage.

All user-owned tables link back to users.id or users.external_id so every
repository query can enforce strict user isolation.
"""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def _utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


class User(Base):
    """Represents a customer identified by an external_id."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    external_id = Column(String(128), unique=True, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class ChatSession(Base):
    """Represents a conversation session belonging to a single user."""

    __tablename__ = "chat_sessions"

    id = Column(String(128), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Message(Base):
    """Stores a single redacted chat turn (user or assistant) in a session."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(128), ForeignKey("chat_sessions.id"), nullable=False, index=True)
    role = Column(String(32), nullable=False)
    content_redacted = Column(Text, nullable=False)
    trace_id = Column(String(64), nullable=True)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Memory(Base):
    """Stores a long-term user fact deduplicated by (user_id, normalized_key)."""

    __tablename__ = "memories"
    __table_args__ = (
        UniqueConstraint("user_id", "normalized_key", name="uq_memories_user_key"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    fact = Column(Text, nullable=False)
    normalized_key = Column(String(256), nullable=False)
    source_session_id = Column(String(128), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Order(Base):
    """Stores customer order status records for the order lookup tool."""

    __tablename__ = "orders"

    order_id = Column(String(64), primary_key=True)
    user_external_id = Column(String(128), nullable=False, index=True)
    status = Column(String(64), nullable=False)
    item = Column(String(256), nullable=False)
    eta_date = Column(String(32), nullable=False)


class Ticket(Base):
    """Stores customer support tickets with optional idempotency key protection."""

    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    summary = Column(Text, nullable=False)
    priority = Column(String(32), nullable=False)
    status = Column(String(32), default="open", nullable=False)
    idempotency_key = Column(String(256), unique=True, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Usage(Base):
    """Tracks daily token consumption and estimated cost per user."""

    __tablename__ = "usage"
    __table_args__ = (
        UniqueConstraint("user_external_id", "date", name="uq_usage_user_date"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_external_id = Column(String(128), nullable=False, index=True)
    date = Column(String(16), nullable=False)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    est_cost_usd = Column(Float, default=0.0, nullable=False)
