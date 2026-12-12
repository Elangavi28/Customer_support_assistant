"""Tests for LLM retry behavior on 429/503 and fallback reply after repeated failures."""

from app.llm.fake_client import FakeLLMClient
from app.services.chat_service import handle_message


def test_transient_429_retried_and_succeeds(db_session, fake_redis, kb_index):
    """Two simulated 429 errors are retried and still produce a normal reply."""
    retries = []
    client = FakeLLMClient(
        fail_first_n=2,
        fail_status_code=429,
        max_retries=3,
        on_retry=lambda: retries.append(1),
    )
    res = handle_message(
        db=db_session,
        llm_client=client,
        user_external_id="user_1",
        session_id="retry-ok",
        message="What is your shipping policy?",
    )
    assert len(retries) == 2
    assert res.guardrails["llm_fallback"] is False
    assert res.reply


def test_repeated_503_triggers_fallback_reply(db_session, fake_redis, kb_index):
    """When all retries fail, handle_message returns the fallback reply with sources=[]."""
    client = FakeLLMClient(fail_first_n=5, fail_status_code=503, max_retries=3)
    res = handle_message(
        db=db_session,
        llm_client=client,
        user_external_id="user_1",
        session_id="retry-fail",
        message="What is your return policy?",
    )
    assert res.guardrails["llm_fallback"] is True
    assert res.sources == []
    assert "temporarily unavailable" in res.reply.lower()
    assert "ticket" in res.reply.lower()
