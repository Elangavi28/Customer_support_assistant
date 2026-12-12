"""OpenAI-compatible LLM client for Groq and Gemini free tiers.

Uses the official openai Python SDK with a configurable base_url and api_key,
adds simple free-tier throttling between calls, and retries transient errors.
"""

import json
import logging
import time
from typing import Any, Callable
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings
from app.llm.base import LLMClient
from app.llm.types import LLMResponse, ToolCall, Usage

logger = logging.getLogger(__name__)


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Return True only for timeouts, HTTP 429, and HTTP 5xx errors."""
    if isinstance(exc, (BadRequestError, AuthenticationError)):
        return False
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return status == 429 or (status is not None and status >= 500)
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return False


class OpenAICompatibleClient(LLMClient):
    """Synchronous LLM client for Groq and Gemini OpenAI-compatible endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        min_seconds_between_calls: float | None = None,
        max_retries: int | None = None,
        timeout_seconds: float = 30.0,
        on_retry: Callable[[], None] | None = None,
    ):
        """Initialize the OpenAI SDK client, throttling interval, and retry policy."""
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.min_seconds_between_calls = (
            min_seconds_between_calls
            if min_seconds_between_calls is not None
            else settings.llm_min_seconds_between_calls
        )
        self.max_retries = max_retries if max_retries is not None else settings.llm_max_retries
        self.on_retry = on_retry
        self._last_call_ts = 0.0
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,  # Tenacity handles retries explicitly.
        )

    def _throttle(self) -> None:
        """Sleep if needed to respect LLM_MIN_SECONDS_BETWEEN_CALLS."""
        if self.min_seconds_between_calls <= 0 or self._last_call_ts == 0.0:
            self._last_call_ts = time.monotonic()
            return
        elapsed = time.monotonic() - self._last_call_ts
        remaining = self.min_seconds_between_calls - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_call_ts = time.monotonic()

    def _before_sleep(self, retry_state) -> None:
        """Log and record a metric before retrying a failed LLM call."""
        logger.warning("Retrying LLM call (attempt %s).", retry_state.attempt_number)
        if self.on_retry is not None:
            self.on_retry()

    def _call_once(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        """Execute a single chat completion call and normalize the response."""
        self._throttle()

        full_messages = [{"role": "system", "content": system}] + list(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": full_messages,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message
        content = message.content or ""

        parsed_tool_calls: list[ToolCall] = []
        if getattr(message, "tool_calls", None):
            for tc in message.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}
                parsed_tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    )
                )

        usage_obj = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
        )
        return LLMResponse(
            content=content,
            tool_calls=parsed_tool_calls,
            usage=usage,
            model=getattr(response, "model", self.model) or self.model,
        )

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Call the provider with exponential backoff retries on transient errors."""
        retrying = Retrying(
            stop=stop_after_attempt(max(1, self.max_retries)),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(is_retryable_llm_error),
            before_sleep=self._before_sleep,
            reraise=True,
        )
        return retrying(self._call_once, system, messages, tools)
