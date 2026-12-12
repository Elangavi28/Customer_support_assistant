"""Tests for output guardrails (prompt echo, API keys, cross-customer IDs, policy claims)."""

from app.guardrails.output_guard import CONFIRM_NOTICE, check_output
from app.services.prompts import SYSTEM_PROMPT


def test_output_guard_blocks_system_prompt_echo():
    """Replies echoing the system prompt are blocked."""
    res = check_output(
        reply=SYSTEM_PROMPT,
        system_prompt=SYSTEM_PROMPT,
        other_user_order_ids=[],
        has_kb_chunks=True,
    )
    assert res.blocked is True
    assert res.reason == "system_prompt_echo"


def test_output_guard_blocks_key_like_strings():
    """Replies containing API-key-like tokens are blocked."""
    res = check_output(
        reply="Here is the key: gsk_1234567890abcdef12345",
        system_prompt=SYSTEM_PROMPT,
        other_user_order_ids=[],
        has_kb_chunks=True,
    )
    assert res.blocked is True
    assert res.reason == "key_leak"


def test_output_guard_blocks_other_customer_order_id():
    """Replies mentioning another user's order ID are blocked."""
    res = check_output(
        reply="Order ORD-1004 is shipped.",
        system_prompt=SYSTEM_PROMPT,
        other_user_order_ids=["ORD-1004"],
        has_kb_chunks=True,
    )
    assert res.blocked is True
    assert res.reason == "cross_customer_order_id"


def test_output_guard_appends_confirmation_for_ungrounded_policy():
    """Policy claims without KB chunks get a confirmation notice."""
    res = check_output(
        reply="You get a full refund within 30 days.",
        system_prompt=SYSTEM_PROMPT,
        other_user_order_ids=[],
        has_kb_chunks=False,
    )
    assert res.blocked is False
    assert res.ungrounded_policy_notice_added is True
    assert CONFIRM_NOTICE in res.reply
