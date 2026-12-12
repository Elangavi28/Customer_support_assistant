"""Custom exception types for guardrails, rate limiting, budgets, and tools.

Separating domain errors from HTTP handling keeps the chat pipeline
independent of FastAPI and easy to test directly.
"""


class GuardrailBlocked(Exception):
    """Raised when a guardrail rejects a request (for example, out of scope)."""

    def __init__(self, message: str, guardrail_type: str = "scope"):
        super().__init__(message)
        self.message = message
        self.guardrail_type = guardrail_type


class RateLimited(Exception):
    """Raised when a user exceeds the per-minute request limit."""

    def __init__(self, message: str = "Rate limit exceeded. Please slow down.", retry_after: int = 60):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


class BudgetExceeded(Exception):
    """Raised when a user reaches or exceeds their daily token cap."""

    def __init__(self, message: str = "Daily token cap reached. Please try again tomorrow."):
        super().__init__(message)
        self.message = message


class ToolError(Exception):
    """Raised internally when a tool fails validation or execution."""

    def __init__(self, message: str, code: str = "tool_error"):
        super().__init__(message)
        self.message = message
        self.code = code
