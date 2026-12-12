"""Pydantic v2 request and response schemas for the FastAPI endpoints."""

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    reply: str
    sources: list[str]
    tools_used: list[str]
    memories_used: list[str]
    trace_id: str
    guardrails: dict[str, Any]
    tokens: dict[str, int]
    est_cost_usd: float


class MemoryItem(BaseModel):
    """Serialized long-term memory record."""

    id: int
    fact: str
    normalized_key: str
    source_session_id: str | None = None
    created_at: datetime


class MemoriesResponse(BaseModel):
    """Response body for GET /users/{user_id}/memories."""

    user_id: str
    memories: list[MemoryItem]


class MessageItem(BaseModel):
    """Serialized redacted chat message."""

    id: int
    role: str
    content_redacted: str
    trace_id: str | None = None
    created_at: datetime


class SessionMessagesResponse(BaseModel):
    """Response body for GET /sessions/{session_id}/messages."""

    session_id: str
    messages: list[MessageItem]


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    database: str
    redis: str
