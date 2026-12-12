"""FastMCP server exposing support tools and knowledge-base resources over stdio.

Reuses the exact same tool handlers in app/tools/ so behavior and user
isolation match the FastAPI chat pipeline.
"""

import json
from typing import Literal
from mcp.server.fastmcp import FastMCP

from app.config import settings
from app.db.database import SessionLocal, init_db, seed_if_empty
from app.db.repository import get_or_create_user
from app.tools.kb_search import SearchKnowledgeBaseArgs, search_knowledge_base_handler
from app.tools.orders import GetOrderStatusArgs, get_order_status_handler
from app.tools.registry import ToolContext
from app.tools.tickets import CreateSupportTicketArgs, create_support_ticket_handler

mcp = FastMCP("support-chatbot-memory")


def _build_context(user_id: str) -> tuple[object, ToolContext]:
    """Open a DB session, ensure the user exists, and return (db, ToolContext)."""
    init_db()
    db = SessionLocal()
    seed_if_empty(db)
    user = get_or_create_user(db, user_id)
    ctx = ToolContext(db=db, user_id=user.id, user_external_id=user_id)
    return db, ctx


@mcp.tool()
def get_order_status(user_id: str, order_id: str) -> dict:
    """Look up the status of an order belonging to user_id."""
    db, ctx = _build_context(user_id)
    try:
        args = GetOrderStatusArgs(order_id=order_id)
        return get_order_status_handler(ctx, args)
    finally:
        db.close()


@mcp.tool()
def create_support_ticket(
    user_id: str,
    summary: str,
    priority: Literal["low", "medium", "high"] = "medium",
) -> dict:
    """Create a support ticket for user_id."""
    db, ctx = _build_context(user_id)
    try:
        args = CreateSupportTicketArgs(summary=summary, priority=priority)
        return create_support_ticket_handler(ctx, args)
    finally:
        db.close()


@mcp.tool()
def search_knowledge_base(user_id: str, query: str) -> dict:
    """Search the FAQ knowledge base for support policies."""
    db, ctx = _build_context(user_id)
    try:
        args = SearchKnowledgeBaseArgs(query=query)
        return search_knowledge_base_handler(ctx, args)
    finally:
        db.close()


@mcp.resource("kb://files")
def list_kb_files() -> str:
    """List available FAQ markdown filenames in data/kb."""
    if not settings.kb_dir.exists():
        return json.dumps([])
    names = sorted(
        p.name for p in settings.kb_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    return json.dumps(names)


@mcp.resource("kb://file/{name}")
def read_kb_file(name: str) -> str:
    """Return the contents of a single FAQ file from data/kb."""
    safe_name = name.replace("/", "").replace("\\", "")
    target = settings.kb_dir / safe_name
    if not target.exists() or not target.is_file():
        return f"Knowledge base file not found: {safe_name}"
    return target.read_text(encoding="utf-8")


def main() -> None:
    """Run the FastMCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
