"""Order status lookup tool filtered strictly to the requesting customer."""

from typing import Any
from pydantic import BaseModel, Field

from app.db.repository import get_order_for_user, list_orders_for_user
from app.tools.registry import ToolContext, ToolSpec


class GetOrderStatusArgs(BaseModel):
    """Arguments for get_order_status."""

    order_id: str = Field(..., min_length=1, max_length=64, description="Order ID, e.g. ORD-1001")


class ListMyOrdersArgs(BaseModel):
    """Arguments for list_my_orders (none required; scoped to requesting user)."""


def get_order_status_handler(ctx: ToolContext, args: GetOrderStatusArgs) -> dict[str, Any]:
    """Look up an order belonging to the requesting user."""
    normalized_id = args.order_id.strip().upper()
    order = get_order_for_user(ctx.db, order_id=normalized_id, user_external_id=ctx.user_external_id)
    if order is None:
        return {
            "ok": False,
            "error": "not_found",
            "message": f"Order {normalized_id} was not found for your account.",
        }
    return {
        "ok": True,
        "order_id": order.order_id,
        "status": order.status,
        "item": order.item,
        "eta_date": order.eta_date,
    }


def list_my_orders_handler(ctx: ToolContext, args: ListMyOrdersArgs) -> dict[str, Any]:
    """List all orders belonging to the requesting user."""
    orders = list_orders_for_user(ctx.db, user_external_id=ctx.user_external_id)
    return {
        "ok": True,
        "count": len(orders),
        "orders": [
            {
                "order_id": o.order_id,
                "status": o.status,
                "item": o.item,
                "eta_date": o.eta_date,
            }
            for o in orders
        ],
    }


GET_ORDER_STATUS_SPEC = ToolSpec(
    name="get_order_status",
    description="Look up the status, item, and ETA of one of the current user's orders.",
    args_model=GetOrderStatusArgs,
    handler=get_order_status_handler,
)

LIST_MY_ORDERS_SPEC = ToolSpec(
    name="list_my_orders",
    description="List all orders and total order count for the current requesting user.",
    args_model=ListMyOrdersArgs,
    handler=list_my_orders_handler,
)
