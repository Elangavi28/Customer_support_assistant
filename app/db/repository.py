"""Repository functions for all database reads and writes.

Every query that accesses user-owned records filters explicitly by user_id
or user_external_id to guarantee strict cross-customer isolation.
"""

from datetime import datetime, timezone
from sqlalchemy.orm import Session

from app.db.models import User, ChatSession, Message, Memory, Order, Ticket, Usage


def get_or_create_user(db: Session, external_id: str) -> User:
    """Return an existing user by external_id, or create one if missing."""
    user = db.query(User).filter(User.external_id == external_id).first()
    if user is None:
        user = User(external_id=external_id)
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def get_user_by_external_id(db: Session, external_id: str) -> User | None:
    """Look up a user by external_id without creating one."""
    return db.query(User).filter(User.external_id == external_id).first()


def get_or_create_session(db: Session, session_id: str, user_id: int) -> ChatSession:
    """Return a session owned by user_id, or create it if it does not exist."""
    session = (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
        .first()
    )
    if session is None:
        session = ChatSession(id=session_id, user_id=user_id)
        db.add(session)
        db.commit()
        db.refresh(session)
    return session


def get_session_for_user(db: Session, session_id: str, user_id: int) -> ChatSession | None:
    """Return a chat session only if it belongs to the given user_id."""
    return (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
        .first()
    )


def get_recent_messages(
    db: Session, session_id: str, user_id: int, limit: int = 10
) -> list[Message]:
    """Return the most recent messages in a session owned by user_id."""
    rows = (
        db.query(Message)
        .join(ChatSession, Message.session_id == ChatSession.id)
        .filter(Message.session_id == session_id, ChatSession.user_id == user_id)
        .order_by(Message.id.desc())
        .limit(limit)
        .all()
    )
    return list(reversed(rows))


def get_all_session_messages(
    db: Session, session_id: str, user_id: int | None = None
) -> list[Message]:
    """Return all messages for a session, optionally filtered by user_id."""
    query = db.query(Message).join(ChatSession, Message.session_id == ChatSession.id)
    query = query.filter(Message.session_id == session_id)
    if user_id is not None:
        query = query.filter(ChatSession.user_id == user_id)
    return query.order_by(Message.id.asc()).all()


def save_turn_messages(
    db: Session,
    session_id: str,
    user_text_redacted: str,
    assistant_text_redacted: str,
    trace_id: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[Message, Message]:
    """Persist both the user and assistant messages in a single transaction."""
    user_msg = Message(
        session_id=session_id,
        role="user",
        content_redacted=user_text_redacted,
        trace_id=trace_id,
        input_tokens=input_tokens,
        output_tokens=0,
    )
    assistant_msg = Message(
        session_id=session_id,
        role="assistant",
        content_redacted=assistant_text_redacted,
        trace_id=trace_id,
        input_tokens=0,
        output_tokens=output_tokens,
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)
    return user_msg, assistant_msg


def list_memories_for_user(db: Session, user_id: int, limit: int = 50) -> list[Memory]:
    """Return long-term memories belonging to user_id, newest first."""
    return (
        db.query(Memory)
        .filter(Memory.user_id == user_id)
        .order_by(Memory.id.desc())
        .limit(limit)
        .all()
    )


def upsert_memory(
    db: Session,
    user_id: int,
    fact: str,
    normalized_key: str,
    source_session_id: str | None = None,
) -> Memory:
    """Insert a memory or update its text if normalized_key already exists for user_id."""
    existing = (
        db.query(Memory)
        .filter(Memory.user_id == user_id, Memory.normalized_key == normalized_key)
        .first()
    )
    if existing is not None:
        existing.fact = fact
        existing.source_session_id = source_session_id
        db.commit()
        db.refresh(existing)
        return existing

    memory = Memory(
        user_id=user_id,
        fact=fact,
        normalized_key=normalized_key,
        source_session_id=source_session_id,
    )
    db.add(memory)
    db.commit()
    db.refresh(memory)
    return memory


def delete_memory_for_user(db: Session, user_id: int, memory_id: int) -> bool:
    """Delete a memory only if it belongs to user_id. Return True if deleted."""
    memory = (
        db.query(Memory)
        .filter(Memory.id == memory_id, Memory.user_id == user_id)
        .first()
    )
    if memory is None:
        return False
    db.delete(memory)
    db.commit()
    return True


def get_order_for_user(db: Session, order_id: str, user_external_id: str) -> Order | None:
    """Return an order only when it belongs to user_external_id."""
    return (
        db.query(Order)
        .filter(Order.order_id == order_id, Order.user_external_id == user_external_id)
        .first()
    )


def list_orders_for_user(db: Session, user_external_id: str) -> list[Order]:
    """Return all orders belonging to user_external_id."""
    return (
        db.query(Order)
        .filter(Order.user_external_id == user_external_id)
        .order_by(Order.order_id.asc())
        .all()
    )


def list_other_user_order_ids(db: Session, user_external_id: str) -> list[str]:
    """Return order IDs belonging to other users for output guard checks."""
    rows = (
        db.query(Order.order_id)
        .filter(Order.user_external_id != user_external_id)
        .all()
    )
    return [row[0] for row in rows]


def create_ticket_idempotent(
    db: Session,
    user_id: int,
    summary: str,
    priority: str,
    idempotency_key: str | None = None,
) -> tuple[Ticket, bool]:
    """Create a support ticket or return the existing one if idempotency_key matches."""
    if idempotency_key:
        existing = (
            db.query(Ticket)
            .filter(Ticket.idempotency_key == idempotency_key, Ticket.user_id == user_id)
            .first()
        )
        if existing is not None:
            return existing, False

    ticket = Ticket(
        user_id=user_id,
        summary=summary,
        priority=priority,
        status="open",
        idempotency_key=idempotency_key,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ticket, True


def get_today_date_str() -> str:
    """Return today's UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_daily_usage(db: Session, user_external_id: str, date_str: str | None = None) -> Usage | None:
    """Return the daily usage record for a user on date_str."""
    day = date_str or get_today_date_str()
    return (
        db.query(Usage)
        .filter(Usage.user_external_id == user_external_id, Usage.date == day)
        .first()
    )


def add_daily_usage(
    db: Session,
    user_external_id: str,
    input_tokens: int,
    output_tokens: int,
    est_cost_usd: float,
    date_str: str | None = None,
) -> Usage:
    """Increment the daily token and cost counters for a user."""
    day = date_str or get_today_date_str()
    usage = get_daily_usage(db, user_external_id, day)
    if usage is None:
        usage = Usage(
            user_external_id=user_external_id,
            date=day,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            est_cost_usd=est_cost_usd,
        )
        db.add(usage)
    else:
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens
        usage.est_cost_usd += est_cost_usd
    db.commit()
    db.refresh(usage)
    return usage
