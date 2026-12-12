"""Idempotent support ticket creation tool."""

from typing import Any, Literal
from pydantic import BaseModel, Field

from app.db.repository import create_ticket_idempotent
from app.tools.registry import ToolContext, ToolSpec


class CreateSupportTicketArgs(BaseModel):
    """Arguments for create_support_ticket."""

    summary: str = Field(..., min_length=3, max_length=500, description="Short summary of the issue")
    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Ticket priority: low, medium, or high",
    )


def create_support_ticket_handler(
    ctx: ToolContext, args: CreateSupportTicketArgs
) -> dict[str, Any]:
    """Create a support ticket for the user, respecting any idempotency key."""
    ticket, created = create_ticket_idempotent(
        db=ctx.db,
        user_id=ctx.user_id,
        summary=args.summary.strip(),
        priority=args.priority,
        idempotency_key=ctx.idempotency_key,
    )
    return {
        "ok": True,
        "ticket_id": ticket.id,
        "status": ticket.status,
        "priority": ticket.priority,
        "summary": ticket.summary,
        "created": created,
    }


CREATE_SUPPORT_TICKET_SPEC = ToolSpec(
    name="create_support_ticket",
    description="Create a customer support ticket for issues that need human follow-up.",
    args_model=CreateSupportTicketArgs,
    handler=create_support_ticket_handler,
)
