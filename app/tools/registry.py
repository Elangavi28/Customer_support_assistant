"""Tool registry mapping tool names to schemas, argument models, and handlers.

Keeps tool metadata in one place so both the FastAPI chat loop and the MCP
server can expose the exact same tools and argument validation.
"""

from dataclasses import dataclass
from typing import Any, Callable
from pydantic import BaseModel


@dataclass
class ToolContext:
    """Execution context passed into every tool handler."""

    db: Any
    user_id: int
    user_external_id: str
    idempotency_key: str | None = None


@dataclass
class ToolSpec:
    """Definition of a callable support tool."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], dict[str, Any]]

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert this ToolSpec into an OpenAI function-calling schema dict."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Registry holding all available ToolSpec objects."""

    def __init__(self, specs: list[ToolSpec] | None = None):
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs or []:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        """Register a ToolSpec by its name."""
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """Look up a ToolSpec by name."""
        return self._specs.get(name)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Return all registered tools in OpenAI tool-calling format."""
        return [spec.to_openai_tool() for spec in self._specs.values()]
