"""Tests for idempotent /chat handling and single-ticket creation."""

from app.db.models import Ticket
from app.llm.fake_client import FakeLLMClient
from app.services.chat_service import handle_message


def test_idempotency_same_key_returns_cached_and_creates_one_ticket(
    db_session, fake_redis, kb_index
):
    """Sending the same Idempotency-Key twice replays the reply and creates one ticket."""
    before = db_session.query(Ticket).count()
    client1 = FakeLLMClient()
    client2 = FakeLLMClient()

    r1 = handle_message(
        db=db_session,
        llm_client=client1,
        user_external_id="user_1",
        session_id="idem-sess",
        message="Please create a support ticket for my broken headphones.",
        idempotency_key="idem-test-123",
    )
    r2 = handle_message(
        db=db_session,
        llm_client=client2,
        user_external_id="user_1",
        session_id="idem-sess",
        message="Please create a support ticket for my broken headphones.",
        idempotency_key="idem-test-123",
    )

    after = db_session.query(Ticket).count()
    assert after - before == 1
    assert r1.idempotent_replayed is False
    assert r2.idempotent_replayed is True
    assert r1.reply == r2.reply
    assert len(client2.calls) == 0
