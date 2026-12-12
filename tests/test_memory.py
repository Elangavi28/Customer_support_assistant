"""Tests for short-term memory, long-term memory deduplication, and fact extraction."""

from app.db.repository import get_or_create_session, get_or_create_user, save_turn_messages
from app.llm.fake_client import FakeLLMClient
from app.llm.types import LLMResponse
from app.memory.extractor import extract_and_save_facts, parse_extracted_facts
from app.memory.long_term import delete_fact, list_facts, save_fact
from app.memory.short_term import append_short_term_turn, get_short_term_messages


def test_short_term_memory_write_through_and_db_fallback(db_session, fake_redis):
    """Short-term memory reads from Redis and falls back to DB on cache miss."""
    user = get_or_create_user(db_session, "mem_user")
    get_or_create_session(db_session, "sess_mem", user.id)
    save_turn_messages(db_session, "sess_mem", "Hello support", "Hi there", "tr1", 10, 10)

    # Cache miss -> reads DB and backfills Redis
    msgs = get_short_term_messages(db_session, "sess_mem", user.id)
    assert len(msgs) == 2
    assert msgs[0]["content"] == "Hello support"

    # Write-through adds new turn to Redis
    append_short_term_turn("sess_mem", "Check order", "Checking now")
    msgs2 = get_short_term_messages(db_session, "sess_mem", user.id)
    assert len(msgs2) == 4
    assert msgs2[-1]["content"] == "Checking now"


def test_long_term_memory_dedupe_and_user_isolation(db_session):
    """Duplicate normalized keys update in place, and delete is user-scoped."""
    u1 = get_or_create_user(db_session, "lt_u1")
    u2 = get_or_create_user(db_session, "lt_u2")

    m1 = save_fact(db_session, u1.id, "Prefers email", normalized_key="contact preference")
    m1_updated = save_fact(db_session, u1.id, "Prefers email updates", normalized_key="contact preference")
    assert m1.id == m1_updated.id

    facts_u1 = list_facts(db_session, u1.id)
    assert len(facts_u1) == 1
    assert facts_u1[0].fact == "Prefers email updates"

    # u2 cannot delete u1's memory
    assert delete_fact(db_session, u2.id, m1.id) is False
    assert delete_fact(db_session, u1.id, m1.id) is True


def test_extractor_handles_invalid_json_and_other_people(db_session):
    """Invalid JSON becomes [] and facts about other people are ignored."""
    assert parse_extracted_facts("not valid json") == []
    parsed = parse_extracted_facts(
        '[{"fact": "My friend likes blue", "key": "friend"}, {"fact": "Owns 4K Webcam", "key": "product"}]'
    )
    assert len(parsed) == 1
    assert parsed[0]["fact"] == "Owns 4K Webcam"

    user = get_or_create_user(db_session, "ext_u1")
    bad_llm = FakeLLMClient(scripted_responses=[LLMResponse(content="{bad json")])
    saved = extract_and_save_facts(db_session, bad_llm, user.id, "s1", "hi", "hello")
    assert saved == []
