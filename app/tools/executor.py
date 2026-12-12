"""Tool executor that validates arguments, enforces a timeout, and returns errors as data.

Tool failures never crash the chat request; instead, structured error payloads
are returned to the LLM so it can recover or explain the issue politely.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any
from pydantic import ValidationError

from app.config import settings
from app.observability.tracing import trace
from app.tools.kb_search import SEARCH_KB_SPEC
from app.tools.orders import GET_ORDER_STATUS_SPEC, LIST_MY_ORDERS_SPEC
from app.tools.registry import ToolContext, ToolRegistry
from app.tools.tickets import CREATE_SUPPORT_TICKET_SPEC


def build_default_registry() -> ToolRegistry:
    """Create the default ToolRegistry with all support tools."""
    return ToolRegistry(
        [
            GET_ORDER_STATUS_SPEC,
            LIST_MY_ORDERS_SPEC,
            CREATE_SUPPORT_TICKET_SPEC,
            SEARCH_KB_SPEC,
        ]
    )


@trace("tool.execute", run_type="tool")
def execute_tool(
    registry: ToolRegistry,
    name: str,
    raw_arguments: dict[str, Any] | None,
    ctx: ToolContext,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Validate arguments and execute a registered tool with a timeout."""
    spec = registry.get(name)
    if spec is None:
        return {"ok": False, "error": "unknown_tool", "message": f"Unknown tool: {name}"}

    try:
        validated = spec.args_model.model_validate(raw_arguments or {})
    except ValidationError as exc:
        return {
            "ok": False,
            "error": "validation_error",
            "message": f"Invalid arguments for {name}: {exc.errors()}",
        }

    limit = timeout_seconds if timeout_seconds is not None else settings.tool_timeout_seconds
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(spec.handler, ctx, validated)
    try:
        result = future.result(timeout=limit)
        return result
    except FuturesTimeoutError:
        return {
            "ok": False,
            "error": "timeout",
            "message": f"Tool {name} timed out after {limit} seconds.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": "execution_error",
            "message": f"Tool {name} failed: {exc}",
        }
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
