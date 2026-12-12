"""Tests for order lookup, ticket creation, KB search, and tool executor."""

import time

from app.db.repository import get_or_create_user
from app.tools.executor import build_default_registry, execute_tool
from app.tools.registry import ToolContext, ToolRegistry, ToolSpec
from pydantic import BaseModel


def test_get_order_status_user_scoped(db_session):
    """Users can see their own orders but get not_found for other users' orders."""
    u1 = get_or_create_user(db_session, "user_1")
    registry = build_default_registry()
    ctx = ToolContext(db=db_session, user_id=u1.id, user_external_id="user_1")

    own_res = execute_tool(registry, "get_order_status", {"order_id": "ORD-1001"}, ctx)
    assert own_res["ok"] is True
    assert own_res["status"] == "shipped"

    other_res = execute_tool(registry, "get_order_status", {"order_id": "ORD-1004"}, ctx)
    assert other_res["ok"] is False
    assert other_res["error"] == "not_found"


def test_list_my_orders_user_scoped(db_session):
    """list_my_orders returns only the requesting user's orders and count."""
    u3 = get_or_create_user(db_session, "user_3")
    registry = build_default_registry()
    ctx = ToolContext(db=db_session, user_id=u3.id, user_external_id="user_3")

    res = execute_tool(registry, "list_my_orders", {}, ctx)
    assert res["ok"] is True
    assert res["count"] == 3
    order_ids = {o["order_id"] for o in res["orders"]}
    assert order_ids == {"ORD-1007", "ORD-1008", "ORD-1015"}


def test_executor_validation_and_timeout_return_structured_errors(db_session):
    """Invalid args and timeouts return structured error dicts instead of raising."""
    u1 = get_or_create_user(db_session, "user_1")
    registry = build_default_registry()
    ctx = ToolContext(db=db_session, user_id=u1.id, user_external_id="user_1")

    bad_args = execute_tool(registry, "get_order_status", {}, ctx)
    assert bad_args["ok"] is False
    assert bad_args["error"] == "validation_error"

    class SlowArgs(BaseModel):
        delay: float = 0.5

    def _slow_handler(_ctx, args: SlowArgs):
        time.sleep(args.delay)
        return {"ok": True}

    slow_registry = ToolRegistry([ToolSpec("slow", "slow tool", SlowArgs, _slow_handler)])
    timeout_res = execute_tool(slow_registry, "slow", {"delay": 2.0}, ctx, timeout_seconds=1)
    assert timeout_res["ok"] is False
    assert timeout_res["error"] == "timeout"
