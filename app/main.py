"""FastAPI application entrypoint, routes, dependency wiring, and startup hooks.

All routes use synchronous `def` handlers and BackgroundTasks for post-reply
fact extraction so the codebase stays simple and easy to debug.
"""

from typing import Generator
import uuid
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.cache.redis_client import get_redis
from app.config import settings
from app.db.database import SessionLocal, check_db_health, init_db, seed_if_empty
from app.db.repository import get_all_session_messages, get_user_by_external_id
from app.errors import BudgetExceeded, GuardrailBlocked, RateLimited
from app.llm.base import LLMClient
from app.llm.factory import get_llm_client
from app.memory.extractor import run_extraction_background
from app.memory.long_term import delete_fact, list_facts
from app.observability.logging import configure_logging
from app.observability.metrics import llm_retries_total, render_metrics
from app.rag.index import load_or_build_index
from app.rag.retriever import set_kb_index
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MemoriesResponse,
    MemoryItem,
    MessageItem,
    SessionMessagesResponse,
)
from app.security import verify_api_key
from app.services.chat_service import IdempotencyInFlightError, handle_message

configure_logging()

app = FastAPI(
    title="support-chatbot-memory",
    description="Customer support chatbot with memory, RAG, tool calling, guardrails, and observability.",
    version="1.0.0",
)

_llm_client_override: LLMClient | None = None


def set_llm_client(client: LLMClient | None) -> None:
    """Override the LLM client used by FastAPI routes (for tests and evals)."""
    global _llm_client_override
    _llm_client_override = client


def get_db() -> Generator[Session, None, None]:
    """Yield a synchronous SQLAlchemy session and close it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_active_llm_client() -> LLMClient:
    """Return the overridden LLM client or construct one from Settings."""
    if _llm_client_override is not None:
        return _llm_client_override
    return get_llm_client(
        settings,
        use_fake_if_missing_key=False,
        on_retry=lambda: llm_retries_total.inc(),
    )


@app.on_event("startup")
def on_startup() -> None:
    """Initialize SQLite tables, seed demo data if empty, and load the FAISS index."""
    init_db()
    db = SessionLocal()
    try:
        seed_if_empty(db)
    finally:
        db.close()
    try:
        kb_index = load_or_build_index()
        set_kb_index(kb_index)
    except Exception:
        # Index can also be built lazily or via scripts/build_index.py.
        pass


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    response: Response,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    _api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
    llm_client: LLMClient = Depends(get_active_llm_client),
):
    """Process a customer support message through guardrails, RAG, memory, and tools."""
    if not check_db_health(db):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is unavailable.",
        )

    try:
        result = handle_message(
            db=db,
            llm_client=llm_client,
            user_external_id=payload.user_id,
            session_id=payload.session_id,
            message=payload.message,
            idempotency_key=idempotency_key,
        )
    except IdempotencyInFlightError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
            headers={"Retry-After": "2", "X-Trace-Id": uuid.uuid4().hex},
        )
    except RateLimited as exc:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": exc.message},
            headers={"Retry-After": str(exc.retry_after), "X-Trace-Id": uuid.uuid4().hex},
        )
    except BudgetExceeded as exc:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": exc.message},
            headers={"X-Trace-Id": uuid.uuid4().hex},
        )
    except GuardrailBlocked as exc:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": exc.message, "guardrail": exc.guardrail_type},
            headers={"X-Trace-Id": uuid.uuid4().hex},
        )

    response.headers["X-Trace-Id"] = result.trace_id
    if result.idempotent_replayed:
        response.headers["Idempotent-Replayed"] = "true"
    elif result.should_extract_memories and result.user_db_id:
        background_tasks.add_task(
            run_extraction_background,
            llm_client,
            result.user_db_id,
            payload.session_id,
            result.user_text_redacted,
            result.reply,
        )

    return ChatResponse(**result.to_response_dict())


@app.get("/users/{user_id}/memories", response_model=MemoriesResponse)
def get_user_memories(
    user_id: str,
    response: Response,
    _api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """List saved long-term memories for a given user."""
    response.headers["X-Trace-Id"] = uuid.uuid4().hex
    user = get_user_by_external_id(db, user_id)
    if user is None:
        return MemoriesResponse(user_id=user_id, memories=[])
    rows = list_facts(db, user_id=user.id, limit=50)
    items = [
        MemoryItem(
            id=row.id,
            fact=row.fact,
            normalized_key=row.normalized_key,
            source_session_id=row.source_session_id,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return MemoriesResponse(user_id=user_id, memories=items)


@app.delete("/users/{user_id}/memories/{memory_id}")
def delete_user_memory(
    user_id: str,
    memory_id: int,
    response: Response,
    _api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """Delete a specific long-term memory belonging to user_id."""
    response.headers["X-Trace-Id"] = uuid.uuid4().hex
    user = get_user_by_external_id(db, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    deleted = delete_fact(db, user_id=user.id, memory_id=memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")
    return {"deleted": True, "memory_id": memory_id}


@app.get("/sessions/{session_id}/messages", response_model=SessionMessagesResponse)
def get_session_messages(
    session_id: str,
    response: Response,
    user_id: str | None = None,
    _api_key: str = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    """Return redacted messages for a session, optionally filtered by user_id."""
    response.headers["X-Trace-Id"] = uuid.uuid4().hex
    resolved_user_id: int | None = None
    if user_id:
        user = get_user_by_external_id(db, user_id)
        if user is None:
            return SessionMessagesResponse(session_id=session_id, messages=[])
        resolved_user_id = user.id

    rows = get_all_session_messages(db, session_id=session_id, user_id=resolved_user_id)
    items = [
        MessageItem(
            id=row.id,
            role=row.role,
            content_redacted=row.content_redacted,
            trace_id=row.trace_id,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return SessionMessagesResponse(session_id=session_id, messages=items)


@app.get("/health", response_model=HealthResponse)
def health_check(response: Response, db: Session = Depends(get_db)):
    """Check database and Redis connectivity; return 503 if the database is down."""
    response.headers["X-Trace-Id"] = uuid.uuid4().hex
    db_ok = check_db_health(db)
    redis_ok = get_redis() is not None
    if not db_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "database": "down",
                "redis": "up" if redis_ok else "down",
            },
            headers={"X-Trace-Id": response.headers["X-Trace-Id"]},
        )
    return HealthResponse(
        status="ok",
        database="up",
        redis="up" if redis_ok else "down",
    )


@app.get("/metrics")
def metrics_endpoint(
    response: Response,
    _api_key: str = Depends(verify_api_key),
):
    """Expose Prometheus metrics (protected by X-API-Key)."""
    payload, content_type = render_metrics()
    return Response(
        content=payload,
        media_type=content_type,
        headers={"X-Trace-Id": uuid.uuid4().hex},
    )
