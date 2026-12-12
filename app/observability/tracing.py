"""Optional LangSmith tracing decorator.

When LANGSMITH_TRACING is false (the default), trace() returns an identity
decorator so no LangSmith code or network calls run.
"""

from typing import Callable

from app.config import settings


def trace(name: str, run_type: str = "chain") -> Callable:
    """Return LangSmith @traceable when enabled, or a zero-overhead identity decorator."""
    if not settings.langsmith_tracing:
        def _identity(func: Callable) -> Callable:
            return func
        return _identity

    try:
        from langsmith import traceable

        return traceable(name=name, run_type=run_type, project_name=settings.langsmith_project)
    except Exception:
        def _identity(func: Callable) -> Callable:
            return func
        return _identity
