"""Application configuration loaded from environment variables and .env.

Centralizes all settings, provider defaults, and model pricing so other
modules do not read os.environ directly.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PROVIDER_DEFAULTS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "api_key_env": "GEMINI_API_KEY",
    },
}

# Estimated USD per 1M tokens (free tiers cost 0, but we still compute estimates).
PRICE_PER_1M_TOKENS = {
    "llama-3.3-70b-versatile": {"input": 0.0, "output": 0.0},
    "gemini-2.5-flash": {"input": 0.0, "output": 0.0},
    "fake-model": {"input": 0.0, "output": 0.0},
}


def _get_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    """Parse an integer environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    """Parse a float environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass
class Settings:
    """Typed container for all application configuration values."""

    llm_provider: str
    groq_api_key: str
    gemini_api_key: str
    model_name: str
    llm_min_seconds_between_calls: float
    llm_max_retries: int

    database_url: str
    redis_url: str
    api_key: str

    cache_ttl_seconds: int
    rag_top_k: int
    short_term_window: int
    max_memories_in_prompt: int

    rate_limit_per_min: int
    max_tool_steps: int
    tool_timeout_seconds: int
    max_reply_words: int
    daily_token_cap_per_user: int
    idempotency_ttl_seconds: int

    langsmith_tracing: bool
    langsmith_api_key: str
    langsmith_project: str

    log_level: str
    backend_url: str
    log_salt: str

    kb_dir: Path
    index_dir: Path
    orders_file: Path

    @property
    def resolved_provider(self) -> str:
        """Return the normalized LLM provider name."""
        return self.llm_provider.strip().lower()

    @property
    def resolved_base_url(self) -> str:
        """Return the OpenAI-compatible base URL for the active provider."""
        provider = self.resolved_provider
        if provider not in PROVIDER_DEFAULTS:
            raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
        return PROVIDER_DEFAULTS[provider]["base_url"]

    @property
    def resolved_model_name(self) -> str:
        """Return MODEL_NAME if set, otherwise the active provider's default."""
        if self.model_name.strip():
            return self.model_name.strip()
        provider = self.resolved_provider
        if provider not in PROVIDER_DEFAULTS:
            raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
        return PROVIDER_DEFAULTS[provider]["default_model"]

    @property
    def resolved_llm_api_key(self) -> str:
        """Return the API key for the active LLM provider."""
        provider = self.resolved_provider
        if provider == "groq":
            return self.groq_api_key
        if provider == "gemini":
            return self.gemini_api_key
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def load_settings() -> Settings:
    """Load settings from environment variables."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "groq"),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        model_name=os.getenv("MODEL_NAME", ""),
        llm_min_seconds_between_calls=_get_float("LLM_MIN_SECONDS_BETWEEN_CALLS", 2.0),
        llm_max_retries=_get_int("LLM_MAX_RETRIES", 3),
        database_url=os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'app.db').as_posix()}"),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        api_key=os.getenv("API_KEY", ""),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", 3600),
        rag_top_k=_get_int("RAG_TOP_K", 4),
        short_term_window=_get_int("SHORT_TERM_WINDOW", 10),
        max_memories_in_prompt=_get_int("MAX_MEMORIES_IN_PROMPT", 15),
        rate_limit_per_min=_get_int("RATE_LIMIT_PER_MIN", 20),
        max_tool_steps=_get_int("MAX_TOOL_STEPS", 3),
        tool_timeout_seconds=_get_int("TOOL_TIMEOUT_SECONDS", 5),
        max_reply_words=_get_int("MAX_REPLY_WORDS", 120),
        daily_token_cap_per_user=_get_int("DAILY_TOKEN_CAP_PER_USER", 50000),
        idempotency_ttl_seconds=_get_int("IDEMPOTENCY_TTL_SECONDS", 86400),
        langsmith_tracing=_get_bool("LANGSMITH_TRACING", False),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY", ""),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "support-chatbot-memory"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        backend_url=os.getenv("BACKEND_URL", "http://localhost:8000"),
        log_salt=os.getenv("LOG_SALT", "support-chatbot-memory-salt"),
        kb_dir=BASE_DIR / "data" / "kb",
        index_dir=BASE_DIR / "data" / "index",
        orders_file=BASE_DIR / "data" / "mock" / "orders.json",
    )


settings = load_settings()
