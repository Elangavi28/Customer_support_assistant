"""Tests ensuring LangSmith tracing is a zero-overhead no-op when disabled."""

import importlib

import app.observability.tracing as tracing_mod
from app.config import settings


def test_tracing_off_returns_identity_decorator(monkeypatch):
    """When LANGSMITH_TRACING is false, trace() returns the original function unchanged."""
    monkeypatch.setattr(settings, "langsmith_tracing", False)
    importlib.reload(tracing_mod)

    def sample(x: int) -> int:
        return x + 1

    decorated = tracing_mod.trace("sample.op", run_type="chain")(sample)
    assert decorated is sample
    assert decorated(2) == 3
