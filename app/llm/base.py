"""Abstract base class for all LLM clients.

Defines a single synchronous chat() method so callers can swap between
Groq, Gemini, and FakeLLMClient without changing business logic.
"""

from abc import ABC, abstractmethod
from typing import Any

from app.llm.types import LLMResponse


class LLMClient(ABC):
    """Interface that every LLM provider client must implement."""

    @abstractmethod
    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and return a normalized LLMResponse."""
