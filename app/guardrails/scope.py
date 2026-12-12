"""Topic scope guardrail that keeps the assistant focused on customer support.

Uses a simple keyword check so out-of-scope requests (such as trivia or
general coding) are politely refused with HTTP 403 before calling the LLM.
"""

from app.errors import GuardrailBlocked
from app.observability.tracing import trace

SUPPORT_KEYWORDS = (
    "order",
    "refund",
    "delivery",
    "account",
    "payment",
    "warranty",
    "return",
    "ticket",
    "password",
    "invoice",
    "shipping",
    "shipped",
    "ship",
    "track",
    "eta",
    "billing",
    "charge",
    "2fa",
    "login",
    "escalate",
    "specialist",
    "damaged",
    "defective",
    "repair",
    "cancel",
    "package",
    "support",
    "contact",
    "preference",
    "status",
    "policy",
    "faq",
    "issue",
    "problem",
)


@trace("guardrail.scope", run_type="chain")
def check_scope(text: str) -> bool:
    """Verify that text matches at least one customer-support keyword, or raise GuardrailBlocked."""
    lowered = text.lower()
    if any(keyword in lowered for keyword in SUPPORT_KEYWORDS):
        return True
    raise GuardrailBlocked(
        "I can only help with customer support topics such as orders, shipping, "
        "returns, payments, warranties, accounts, and support tickets.",
        guardrail_type="scope",
    )
