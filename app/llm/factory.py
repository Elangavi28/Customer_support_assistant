"""Factory for constructing the configured LLM client.

Picks Groq or Gemini from Settings, or returns FakeLLMClient when no API
key is configured and fake fallback is requested.
"""

from app.config import Settings, settings
from app.llm.base import LLMClient
from app.llm.fake_client import FakeLLMClient
from app.llm.openai_compatible import OpenAICompatibleClient


def get_llm_client(
    cfg: Settings | None = None,
    use_fake_if_missing_key: bool = False,
    on_retry=None,
) -> LLMClient:
    """Create an LLMClient from configuration."""
    active_cfg = cfg or settings
    provider = active_cfg.resolved_provider
    api_key = active_cfg.resolved_llm_api_key

    if not api_key and use_fake_if_missing_key:
        return FakeLLMClient(on_retry=on_retry)

    if provider not in {"groq", "gemini"}:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    return OpenAICompatibleClient(
        api_key=api_key or "missing-key",
        base_url=active_cfg.resolved_base_url,
        model=active_cfg.resolved_model_name,
        min_seconds_between_calls=active_cfg.llm_min_seconds_between_calls,
        max_retries=active_cfg.llm_max_retries,
        on_retry=on_retry,
    )
