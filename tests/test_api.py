"""End-to-end FastAPI TestClient integration tests using fakeredis and FakeLLMClient."""

from fastapi.testclient import TestClient

from app.config import settings
from app.db.models import Message
from app.llm.fake_client import FakeLLMClient
from app.main import app, get_db, set_llm_client


def test_api_end_to_end_chat_health_metrics_and_pii(
    db_session, fake_redis, kb_index, monkeypatch
):
    """Verify /health, /chat, PII redaction in DB, /sessions, /users/memories, and /metrics."""
    monkeypatch.setattr(settings, "api_key", "api-secret")
    set_llm_client(FakeLLMClient())

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["database"] == "up"
        assert health.json()["redis"] == "up"

        # PII in user message must be stored redacted.
        chat_resp = client.post(
            "/chat",
            headers={"X-API-Key": "api-secret", "Idempotency-Key": "api-idem-1"},
            json={
                "user_id": "user_1",
                "session_id": "api-sess-1",
                "message": "My email is secret@example.com, what is your shipping policy?",
            },
        )
        assert chat_resp.status_code == 200
        assert "X-Trace-Id" in chat_resp.headers
        data = chat_resp.json()
        assert "email" in data["guardrails"]["pii_redacted"]

        stored_msgs = db_session.query(Message).filter(Message.session_id == "api-sess-1").all()
        assert len(stored_msgs) == 2
        assert "secret@example.com" not in stored_msgs[0].content_redacted

        # Replay with same Idempotency-Key
        replay_resp = client.post(
            "/chat",
            headers={"X-API-Key": "api-secret", "Idempotency-Key": "api-idem-1"},
            json={
                "user_id": "user_1",
                "session_id": "api-sess-1",
                "message": "My email is secret@example.com, what is your shipping policy?",
            },
        )
        assert replay_resp.status_code == 200
        assert replay_resp.headers.get("Idempotent-Replayed") == "true"

        # Out-of-scope returns 403
        oos_resp = client.post(
            "/chat",
            headers={"X-API-Key": "api-secret"},
            json={
                "user_id": "user_1",
                "session_id": "api-sess-1",
                "message": "Tell me a joke about penguins.",
            },
        )
        assert oos_resp.status_code == 403

        # Session messages & memories & metrics
        sess_resp = client.get("/sessions/api-sess-1/messages", headers={"X-API-Key": "api-secret"})
        assert sess_resp.status_code == 200
        assert len(sess_resp.json()["messages"]) == 2

        mem_resp = client.get("/users/user_1/memories", headers={"X-API-Key": "api-secret"})
        assert mem_resp.status_code == 200

        metrics_resp = client.get("/metrics", headers={"X-API-Key": "api-secret"})
        assert metrics_resp.status_code == 200
        assert "requests_total" in metrics_resp.text
    finally:
        app.dependency_overrides.clear()
        set_llm_client(None)
