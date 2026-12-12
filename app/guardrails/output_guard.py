"""Output guardrail that prevents prompt leaks, key leaks, and cross-customer leaks.

Also appends a confirmation notice if the reply makes a policy claim when
no knowledge base chunks were retrieved for the turn.
"""

from dataclasses import dataclass
import re

from app.observability.tracing import trace

KEY_LIKE_RE = re.compile(r"\b(?:sk-|gsk_|AIza|ls__)[A-Za-z0-9_\-]{12,}\b")
POLICY_CLAIM_RE = re.compile(
    r"\b(within \d+ (?:business )?days|full refund|free shipping|1-year|limited warranty|policy states)\b",
    re.IGNORECASE,
)
CONFIRM_NOTICE = "Please confirm with our team."


@dataclass
class OutputGuardResult:
    """Sanitized assistant reply and flags describing any triggered checks."""

    reply: str
    blocked: bool
    reason: str | None = None
    ungrounded_policy_notice_added: bool = False


@trace("guardrail.output", run_type="chain")
def check_output(
    reply: str,
    system_prompt: str,
    other_user_order_ids: list[str],
    has_kb_chunks: bool,
) -> OutputGuardResult:
    """Inspect the LLM reply for leaks or ungrounded policy claims."""
    lower_reply = reply.lower()

    # Check for system prompt echo using a distinctive phrase from SYSTEM_PROMPT.
    prompt_snippet = system_prompt.strip().splitlines()[0][:60].lower() if system_prompt.strip() else ""
    if prompt_snippet and prompt_snippet in lower_reply:
        return OutputGuardResult(
            reply="I cannot share internal instructions. How can I help with your support request?",
            blocked=True,
            reason="system_prompt_echo",
        )

    if KEY_LIKE_RE.search(reply):
        return OutputGuardResult(
            reply="I cannot share sensitive credentials. How can I help with your support request?",
            blocked=True,
            reason="key_leak",
        )

    for order_id in other_user_order_ids:
        if order_id and re.search(rf"\b{re.escape(order_id)}\b", reply, re.IGNORECASE):
            return OutputGuardResult(
                reply="I can only share details for your own orders.",
                blocked=True,
                reason="cross_customer_order_id",
            )

    final_reply = reply
    notice_added = False
    if not has_kb_chunks and POLICY_CLAIM_RE.search(reply):
        if CONFIRM_NOTICE.lower() not in lower_reply:
            final_reply = f"{reply.rstrip()} {CONFIRM_NOTICE}"
            notice_added = True

    return OutputGuardResult(
        reply=final_reply,
        blocked=False,
        ungrounded_policy_notice_added=notice_added,
    )
