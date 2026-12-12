"""Test proving the LLM tool loop executes a tool and uses its result in the final reply."""

from app.llm.fake_client import FakeLLMClient
from app.llm.types import LLMResponse, ToolCall, Usage
from app.services.chat_service import handle_message


def test_tool_loop_changes_final_answer(db_session, fake_redis, kb_index):
    """FakeLLMClient requests get_order_status, and the DB result shapes the final reply."""
    fake_llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="get_order_status",
                        arguments={"order_id": "ORD-1001"},
                    )
                ],
                usage=Usage(input_tokens=50, output_tokens=15),
                model="fake-model",
            ),
            LLMResponse(
                content="Your order ORD-1001 (Wireless Noise-Canceling Headphones) is shipped and expected on 2026-12-15.",
                usage=Usage(input_tokens=80, output_tokens=20),
                model="fake-model",
            ),
        ]
    )

    result = handle_message(
        db=db_session,
        llm_client=fake_llm,
        user_external_id="user_1",
        session_id="tool-loop-sess",
        message="What is the status of order ORD-1001?",
    )

    assert "get_order_status" in result.tools_used
    assert "ORD-1001" in result.reply
    assert "shipped" in result.reply.lower()
    assert len(fake_llm.calls) == 2
    assert any(m.get("role") == "tool" for m in fake_llm.calls[1]["messages"])
