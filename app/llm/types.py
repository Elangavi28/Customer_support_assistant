"""Dataclasses representing normalized LLM responses, tool calls, and token usage.

Using simple dataclasses decouples the chat pipeline from OpenAI SDK types
so both real providers and FakeLLMClient return the exact same structure.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """Represents a single tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    """Token counts reported by an LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    """Normalized response returned by every LLMClient implementation."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
