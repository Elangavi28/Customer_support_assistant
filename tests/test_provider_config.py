"""Tests for Groq and Gemini provider base URL, default model, and non-retryable errors."""

from openai import AuthenticationError, BadRequestError
import httpx

from app.config import Settings
from app.llm.factory import get_llm_client
from app.llm.openai_compatible import OpenAICompatibleClient, is_retryable_llm_error


def _make_settings(provider: str, model_name: str = "") -> Settings:
    """Construct a minimal Settings instance for provider config tests."""
    return Settings(
        llm_provider=provider,
        groq_api_key="gsk_test_key",
        gemini_api_key="AIza_test_key",
        model_name=model_name,
        llm_min_seconds_between_calls=0.0,
        llm_max_retries=3,
        database_url="sqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        api_key="test-api-key",
        cache_ttl_seconds=3600,
        rag_top_k=4,
        short_term_window=10,
        max_memories_in_prompt=15,
        rate_limit_per_min=20,
        max_tool_steps=3,
        tool_timeout_seconds=5,
        max_reply_words=120,
        daily_token_cap_per_user=50000,
        idempotency_ttl_seconds=86400,
        langsmith_tracing=False,
        langsmith_api_key="",
        langsmith_project="test",
        log_level="INFO",
        backend_url="http://localhost:8000",
        log_salt="salt",
        kb_dir=__import__("pathlib").Path("data/kb"),
        index_dir=__import__("pathlib").Path("data/index"),
        orders_file=__import__("pathlib").Path("data/mock/orders.json"),
    )


def test_groq_provider_defaults():
    """Groq selects the Groq base_url and llama-3.3-70b-versatile by default."""
    cfg = _make_settings("groq")
    client = get_llm_client(cfg)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.base_url == "https://api.groq.com/openai/v1"
    assert client.model == "llama-3.3-70b-versatile"


def test_gemini_provider_defaults():
    """Gemini selects the Gemini OpenAI base_url and gemini-2.5-flash by default."""
    cfg = _make_settings("gemini")
    client = get_llm_client(cfg)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert client.model == "gemini-2.5-flash"


def test_400_and_401_are_never_retried():
    """BadRequestError (400) and AuthenticationError (401) are not retryable."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_400 = httpx.Response(400, request=req)
    resp_401 = httpx.Response(401, request=req)
    assert is_retryable_llm_error(BadRequestError("bad", response=resp_400, body=None)) is False
    assert is_retryable_llm_error(AuthenticationError("unauth", response=resp_401, body=None)) is False
