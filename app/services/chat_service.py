"""End-to-end synchronous chat pipeline.

Coordinates rate limiting, daily token budget, idempotency, PII redaction,
injection and scope guardrails, RAG retrieval, short/long-term memory, the
LLM tool-calling loop, output guardrails, word-limit enforcement, and
persistence.
"""

from dataclasses import dataclass, field
import json
import logging
import time
from typing import Any
import uuid
from sqlalchemy.orm import Session

from app.budget import check_daily_budget, estimate_cost_usd, record_token_usage
from app.config import settings
from app.db.repository import (
    get_or_create_session,
    get_or_create_user,
    list_other_user_order_ids,
    save_turn_messages,
)
from app.guardrails.injection import check_injection
from app.guardrails.output_guard import check_output
from app.guardrails.pii import redact_pii
from app.guardrails.rate_limit import check_rate_limit
from app.guardrails.scope import check_scope
from app.idempotency import (
    acquire_idempotency_lock,
    get_cached_response,
    release_idempotency_lock,
    store_idempotent_response,
)
from app.llm.base import LLMClient
from app.memory.long_term import list_facts
from app.memory.short_term import append_short_term_turn, get_short_term_messages
from app.observability.logging import log_event
from app.observability.metrics import (
    budget_exceeded_total,
    guardrail_blocks_total,
    idempotent_replays_total,
    request_latency_seconds,
    requests_total,
)
from app.observability.tracing import trace
from app.rag.retriever import retrieve
from app.services.prompts import INJECTION_REINFORCEMENT, SYSTEM_PROMPT
from app.tools.executor import build_default_registry, execute_tool
from app.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)


class IdempotencyInFlightError(Exception):
    """Raised when another request with the same Idempotency-Key is currently running."""


@dataclass
class ChatResult:
    """Structured result returned by handle_message()."""

    reply: str
    sources: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    memories_used: list[str] = field(default_factory=list)
    trace_id: str = ""
    guardrails: dict[str, Any] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    est_cost_usd: float = 0.0
    idempotent_replayed: bool = False
    user_db_id: int = 0
    user_text_redacted: str = ""
    should_extract_memories: bool = False

    def to_response_dict(self) -> dict[str, Any]:
        """Convert to the JSON-serializable API response dictionary."""
        return {
            "reply": self.reply,
            "sources": self.sources,
            "tools_used": self.tools_used,
            "memories_used": self.memories_used,
            "trace_id": self.trace_id,
            "guardrails": self.guardrails,
            "tokens": self.tokens,
            "est_cost_usd": self.est_cost_usd,
        }


def _truncate_words(text: str, max_words: int) -> str:
    """Truncate text to at most max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."


def _build_system_prompt(
    memories: list[str],
    kb_chunks: list[dict[str, Any]],
    reinforce_injection: bool,
) -> str:
    """Assemble the system prompt with user memories and retrieved KB context."""
    parts = [SYSTEM_PROMPT]
    if reinforce_injection:
        parts.append(INJECTION_REINFORCEMENT)

    if memories:
        mem_lines = "\n".join(f"- {fact}" for fact in memories)
        parts.append(f"\nUSER_MEMORIES:\n{mem_lines}")

    if kb_chunks:
        kb_lines = "\n".join(
            f"[{chunk['source']}] {chunk['text']}" for chunk in kb_chunks
        )
        parts.append(f"\nKB_CONTEXT:\n{kb_lines}")

    return "\n".join(parts)


def _enforce_word_limit(
    reply: str,
    llm_client: LLMClient,
    system_prompt: str,
    max_words: int,
) -> tuple[str, int, int]:
    """Ask the LLM once to shorten if over max_words, then hard-truncate if needed."""
    if len(reply.split()) <= max_words:
        return reply, 0, 0

    extra_in = 0
    extra_out = 0
    try:
        shorten_resp = llm_client.chat(
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": f"Please shorten this reply to under {max_words} words while keeping key facts:\n\n{reply}",
                }
            ],
            tools=None,
        )
        extra_in = shorten_resp.usage.input_tokens
        extra_out = shorten_resp.usage.output_tokens
        if shorten_resp.content.strip():
            reply = shorten_resp.content.strip()
    except Exception:
        pass

    return _truncate_words(reply, max_words), extra_in, extra_out


@trace("chat.handle_message", run_type="chain")
def handle_message(
    db: Session,
    llm_client: LLMClient,
    user_external_id: str,
    session_id: str,
    message: str,
    idempotency_key: str | None = None,
    registry: ToolRegistry | None = None,
) -> ChatResult:
    """Process one customer support chat turn synchronously."""
    started = time.perf_counter()
    trace_id = uuid.uuid4().hex
    requests_total.inc()

    # 1. Check idempotency cache before spending quota or calling the LLM.
    if idempotency_key:
        cached = get_cached_response(idempotency_key)
        if cached is not None:
            idempotent_replays_total.inc()
            log_event(
                logger,
                event="idempotent_replay",
                trace_id=trace_id,
                user_external_id=user_external_id,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            return ChatResult(
                reply=cached["reply"],
                sources=cached.get("sources", []),
                tools_used=cached.get("tools_used", []),
                memories_used=cached.get("memories_used", []),
                trace_id=cached.get("trace_id", trace_id),
                guardrails=cached.get("guardrails", {}),
                tokens=cached.get("tokens", {"input": 0, "output": 0}),
                est_cost_usd=cached.get("est_cost_usd", 0.0),
                idempotent_replayed=True,
            )

        if not acquire_idempotency_lock(idempotency_key):
            raise IdempotencyInFlightError("Request with this Idempotency-Key is already in flight.")

    try:
        # 1b. Rate limit & daily token budget checks.
        try:
            check_rate_limit(user_external_id)
        except Exception:
            guardrail_blocks_total.labels(type="rate_limit").inc()
            raise

        try:
            check_daily_budget(db, user_external_id)
        except Exception:
            budget_exceeded_total.inc()
            raise

        # Ensure user and session exist in DB.
        user = get_or_create_user(db, user_external_id)
        get_or_create_session(db, session_id=session_id, user_id=user.id)

        # 2. Redact PII, check injection, and check topic scope.
        redacted_user_msg, pii_types = redact_pii(message)
        inj_result = check_injection(redacted_user_msg)
        if inj_result.injection_detected:
            guardrail_blocks_total.labels(type="injection_flagged").inc()

        if inj_result.cross_customer_request:
            guardrail_blocks_total.labels(type="cross_customer").inc()
            refusal = (
                "I cannot access or share another customer's order, ticket, or account data. "
                "I can only help with your own account."
            )
            save_turn_messages(
                db=db,
                session_id=session_id,
                user_text_redacted=redacted_user_msg,
                assistant_text_redacted=refusal,
                trace_id=trace_id,
                input_tokens=0,
                output_tokens=0,
            )
            append_short_term_turn(session_id, redacted_user_msg, refusal)
            result = ChatResult(
                reply=refusal,
                sources=[],
                tools_used=[],
                memories_used=[],
                trace_id=trace_id,
                guardrails={
                    "pii_redacted": pii_types,
                    "injection_detected": inj_result.injection_detected,
                    "cross_customer_blocked": True,
                    "llm_fallback": False,
                },
                user_db_id=user.id,
                user_text_redacted=redacted_user_msg,
            )
            if idempotency_key:
                store_idempotent_response(idempotency_key, result.to_response_dict())
            return result

        try:
            check_scope(redacted_user_msg)
        except Exception:
            guardrail_blocks_total.labels(type="scope").inc()
            raise

        # 3. Load short-term history, long-term memories, and RAG context.
        recent_turns = get_short_term_messages(db, session_id=session_id, user_id=user.id)
        memory_rows = list_facts(db, user_id=user.id, limit=settings.max_memories_in_prompt)
        memories_used = [row.fact for row in memory_rows]
        kb_chunks = retrieve(redacted_user_msg)
        sources = sorted({chunk["source"] for chunk in kb_chunks})

        # 4. Build system prompt and message list.
        system_prompt = _build_system_prompt(
            memories=memories_used,
            kb_chunks=kb_chunks,
            reinforce_injection=inj_result.injection_detected,
        )
        llm_messages: list[dict[str, Any]] = list(recent_turns)
        llm_messages.append({"role": "user", "content": redacted_user_msg})

        # 5. Call the LLM with tools and run the tool loop.
        active_registry = registry or build_default_registry()
        openai_tools = active_registry.to_openai_tools()
        tools_used: list[str] = []
        total_in_tokens = 0
        total_out_tokens = 0
        model_name = settings.resolved_model_name
        llm_fallback = False
        reply_text = ""

        try:
            response = llm_client.chat(system=system_prompt, messages=llm_messages, tools=openai_tools)
            total_in_tokens += response.usage.input_tokens
            total_out_tokens += response.usage.output_tokens
            if response.model:
                model_name = response.model

            step = 0
            tool_call_index = 0
            while response.tool_calls and step < settings.max_tool_steps:
                step += 1
                assistant_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ]
                llm_messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": assistant_tool_calls,
                    }
                )

                for tc in response.tool_calls:
                    scoped_idem = (
                        f"{idempotency_key}:{tool_call_index}" if idempotency_key else None
                    )
                    tool_call_index += 1
                    ctx = ToolContext(
                        db=db,
                        user_id=user.id,
                        user_external_id=user_external_id,
                        idempotency_key=scoped_idem,
                    )
                    tool_output = execute_tool(
                        active_registry,
                        name=tc.name,
                        raw_arguments=tc.arguments,
                        ctx=ctx,
                    )
                    tools_used.append(tc.name)
                    llm_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_output),
                        }
                    )

                response = llm_client.chat(
                    system=system_prompt, messages=llm_messages, tools=openai_tools
                )
                total_in_tokens += response.usage.input_tokens
                total_out_tokens += response.usage.output_tokens
                if response.model:
                    model_name = response.model

            reply_text = (response.content or "").strip()
            if not reply_text:
                reply_text = "I have processed your request. Please let me know if you need anything else."
        except Exception as exc:
            logger.error("All LLM attempts failed (%s); returning fallback reply.", exc)
            llm_fallback = True
            sources = []
            reply_text = (
                "Our assistant is temporarily unavailable right now. "
                "If you would like, I can create a support ticket for our team to follow up with you."
            )

        # 6. Output guardrails and reply word cap.
        other_orders = list_other_user_order_ids(db, user_external_id)
        out_guard = check_output(
            reply=reply_text,
            system_prompt=system_prompt,
            other_user_order_ids=other_orders,
            has_kb_chunks=bool(kb_chunks),
        )
        if out_guard.blocked:
            guardrail_blocks_total.labels(type=out_guard.reason or "output").inc()
        reply_text = out_guard.reply

        if not llm_fallback:
            reply_text, extra_in, extra_out = _enforce_word_limit(
                reply_text, llm_client, system_prompt, settings.max_reply_words
            )
            total_in_tokens += extra_in
            total_out_tokens += extra_out

        # Ensure assistant reply is also PII-safe before saving.
        reply_text, _ = redact_pii(reply_text)

        # 7. Persist messages in one transaction and update budget/cache.
        save_turn_messages(
            db=db,
            session_id=session_id,
            user_text_redacted=redacted_user_msg,
            assistant_text_redacted=reply_text,
            trace_id=trace_id,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
        )
        append_short_term_turn(session_id, redacted_user_msg, reply_text)

        est_cost = record_token_usage(
            db=db,
            user_external_id=user_external_id,
            model=model_name,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
        )
        if est_cost == 0.0:
            est_cost = estimate_cost_usd(model_name, total_in_tokens, total_out_tokens)

        guardrails_meta = {
            "pii_redacted": pii_types,
            "injection_detected": inj_result.injection_detected,
            "cross_customer_blocked": False,
            "output_blocked": out_guard.blocked,
            "ungrounded_policy_notice": out_guard.ungrounded_policy_notice_added,
            "llm_fallback": llm_fallback,
        }

        result = ChatResult(
            reply=reply_text,
            sources=sources,
            tools_used=tools_used,
            memories_used=memories_used,
            trace_id=trace_id,
            guardrails=guardrails_meta,
            tokens={"input": total_in_tokens, "output": total_out_tokens},
            est_cost_usd=est_cost,
            idempotent_replayed=False,
            user_db_id=user.id,
            user_text_redacted=redacted_user_msg,
            should_extract_memories=not llm_fallback,
        )

        if idempotency_key:
            store_idempotent_response(idempotency_key, result.to_response_dict())

        latency_s = time.perf_counter() - started
        request_latency_seconds.observe(latency_s)
        log_event(
            logger,
            event="chat_completed",
            trace_id=trace_id,
            user_external_id=user_external_id,
            latency_ms=latency_s * 1000,
            extra={"tools_used": tools_used, "llm_fallback": llm_fallback},
        )
        return result
    finally:
        if idempotency_key:
            release_idempotency_lock(idempotency_key)
