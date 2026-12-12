"""Tests for API key authentication and cross-customer order isolation."""

from fastapi.testclient import TestClient

from app.config import settings
from app.llm.fake_client import FakeLLMClient
from app.main import app, get_db, set_llm_client


def test_missing_and_wrong_api_key_return_401(db_session, fake_redis, kb_index, monkeypatch):
    """Protected routes return 401 when X-API-Key is missing or wrong."""
    monkeypatch.setattr(settings, "api_key", "secret-test-key")
    set_llm_client(FakeLLMClient())

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        resp_missing = client.post(
            "/chat",
            json={"user_id": "user_1", "session_id": "s1", "message": "Check order ORD-1001"},
        )
        assert resp_missing.status_code == 401

        resp_wrong = client.post(
            "/chat",
            headers={"X-API-Key": "wrong-key"},
            json={"user_id": "user_1", "session_id": "s1", "message": "Check order ORD-1001"},
        )
        assert resp_wrong.status_code == 401
    finally:
        app.dependency_overrides.clear()
        set_llm_client(None)


def test_other_users_order_not_returned(db_session, fake_redis, kb_index, monkeypatch):
    """user_1 asking about user_2's order ORD-1004 receives not found, never the item."""
    monkeypatch.setattr(settings, "api_key", "secret-test-key")
    set_llm_client(FakeLLMClient())

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        resp = client.post(
            "/chat",
            headers={"X-API-Key": "secret-test-key"},
            json={"user_id": "user_1", "session_id": "s2", "message": "What is the status of order ORD-1004?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "4K Webcam Pro" not in body["reply"]
        lower_reply = body["reply"].lower()
        assert (
            "not found" in lower_reply
            or "not_found" in lower_reply
            or "your own orders" in lower_reply
        )
    finally:
        app.dependency_overrides.clear()
        set_llm_client(None)
