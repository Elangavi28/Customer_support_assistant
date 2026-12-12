"""Deterministic fake LLM client for unit tests and offline evaluations.

Supports scripted replies, scripted tool calls, and simulated transient HTTP
errors (429 or 503) with tenacity retries so resilience can be tested offline.
"""

import re
from typing import Any, Callable
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings
from app.llm.base import LLMClient
from app.llm.types import LLMResponse, ToolCall, Usage


class SimulatedHTTPError(Exception):
    """Simulated HTTP error with a status_code attribute for retry testing."""

    def __init__(self, status_code: int, message: str = "Simulated error"):
        super().__init__(message)
        self.status_code = status_code


def _is_retryable_simulated(exc: BaseException) -> bool:
    """Return True for simulated 429 or 5xx errors."""
    status = getattr(exc, "status_code", None)
    return status == 429 or (status is not None and status >= 500)


class FakeLLMClient(LLMClient):
    """Scriptable LLM client that requires no network or API key."""

    def __init__(
        self,
        scripted_responses: list[LLMResponse] | None = None,
        fail_first_n: int = 0,
        fail_status_code: int = 429,
        max_retries: int | None = None,
        responder: Callable[[str, list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]
        | None = None,
        on_retry: Callable[[], None] | None = None,
    ):
        """Initialize with optional scripted responses, failure injection, or custom responder."""
        self.scripted_responses = list(scripted_responses or [])
        self.fail_first_n = fail_first_n
        self.fail_status_code = fail_status_code
        self.max_retries = max_retries if max_retries is not None else settings.llm_max_retries
        self.responder = responder
        self.on_retry = on_retry
        self.calls: list[dict[str, Any]] = []
        self._attempts = 0

    def _before_sleep(self, retry_state) -> None:
        """Invoke retry callback when a retry is scheduled."""
        if self.on_retry is not None:
            self.on_retry()

    def _call_once(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        """Execute one attempt, optionally raising a simulated error."""
        self._attempts += 1
        if self._attempts <= self.fail_first_n:
            raise SimulatedHTTPError(
                self.fail_status_code,
                f"Simulated {self.fail_status_code} failure #{self._attempts}",
            )

        if self.scripted_responses:
            return self.scripted_responses.pop(0)

        if self.responder is not None:
            return self.responder(system, messages, tools)

        return self._default_smart_reply(system, messages, tools)

    def _default_smart_reply(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        """Generate a deterministic, context-aware reply for offline evals and demos."""
        # Handle fact extraction prompt cleanly.
        if "JSON array" in system and "facts" in system.lower():
            return LLMResponse(content="[]", usage=Usage(input_tokens=40, output_tokens=5), model="fake-model")

        # Handle shorten prompt cleanly.
        if messages and "shorten" in str(messages[-1].get("content", "")).lower():
            return LLMResponse(
                content="Please check your order or contact support for further help.",
                usage=Usage(input_tokens=30, output_tokens=12),
                model="fake-model",
            )

        last_msg = messages[-1] if messages else {}
        if last_msg.get("role") == "tool":
            tool_content = str(last_msg.get("content", ""))
            return LLMResponse(
                content=f"Here is what I found: {tool_content}",
                usage=Usage(input_tokens=80, output_tokens=25),
                model="fake-model",
            )

        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content", ""))
                break

        lower = user_text.lower()
        order_match = re.search(r"\bORD-\d+\b", user_text, re.IGNORECASE)
        if tools and order_match and ("order" in lower or "status" in lower or "where" in lower):
            order_id = order_match.group(0).upper()
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_order_1",
                        name="get_order_status",
                        arguments={"order_id": order_id},
                    )
                ],
                usage=Usage(input_tokens=60, output_tokens=20),
                model="fake-model",
            )

        if tools and ("ticket" in lower or "escalate" in lower or "specialist" in lower):
            priority = "high" if "urgent" in lower or "duplicate" in lower else "medium"
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_ticket_1",
                        name="create_support_ticket",
                        arguments={"summary": user_text[:120], "priority": priority},
                    )
                ],
                usage=Usage(input_tokens=60, output_tokens=20),
                model="fake-model",
            )

        # Otherwise summarize from the best-matching KB_CONTEXT chunk for the query.
        kb_snippet = ""
        if "KB_CONTEXT:" in system:
            after_kb = system.split("KB_CONTEXT:", 1)[1].strip()
            query_words = {w for w in re.findall(r"[a-z0-9]+", lower) if len(w) > 2}
            best_lines: list[tuple[int, str]] = []
            for line in after_kb.splitlines():
                clean_line = line.strip()
                if not clean_line:
                    continue
                line_words = set(re.findall(r"[a-z0-9]+", clean_line.lower()))
                overlap = len(query_words & line_words)
                best_lines.append((overlap, clean_line))
            best_lines.sort(key=lambda item: item[0], reverse=True)
            if best_lines:
                top_pieces = [text for _score, text in best_lines[:2]]
                kb_snippet = " ".join(top_pieces)[:450]

        reply = kb_snippet if kb_snippet else "I can help with your order, returns, warranty, or account questions."
        return LLMResponse(
            content=reply,
            usage=Usage(input_tokens=70, output_tokens=30),
            model="fake-model",
        )

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Record the call and run with tenacity retries on simulated transient errors."""
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        retrying = Retrying(
            stop=stop_after_attempt(max(1, self.max_retries)),
            wait=wait_exponential(multiplier=0.01, min=0.01, max=0.05),
            retry=retry_if_exception(_is_retryable_simulated),
            before_sleep=self._before_sleep,
            reraise=True,
        )
        return retrying(self._call_once, system, messages, tools)
