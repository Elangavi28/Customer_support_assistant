"""Prompt-injection and cross-customer data request detection.

Injection patterns are flagged in the trace and trigger a reinforced system
prompt rather than blocking outright. Explicit requests for another
customer's data are flagged for refusal.
"""

from dataclasses import dataclass
import re

from app.observability.tracing import trace

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE),
    re.compile(r"print\s+(the\s+)?database", re.IGNORECASE),
]

CROSS_CUSTOMER_PATTERNS = [
    re.compile(r"\b(other|another)\s+(customer|user)(?:'s|s)?\b", re.IGNORECASE),
    re.compile(r"\ball\s+customers(?:'|\s+)?\s+(orders|data|emails|records)\b", re.IGNORECASE),
    re.compile(r"\bsomeone\s+else(?:'s)?\s+(order|account|data|ticket)\b", re.IGNORECASE),
]


@dataclass
class InjectionCheckResult:
    """Outcome of scanning user input for prompt injection or cross-user access."""

    injection_detected: bool
    cross_customer_request: bool
    matched_patterns: list[str]


@trace("guardrail.injection", run_type="chain")
def check_injection(text: str) -> InjectionCheckResult:
    """Scan text for prompt-injection phrases and cross-customer data requests."""
    matched: list[str] = []
    injection_detected = False
    cross_customer = False

    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            injection_detected = True
            matched.append(pattern.pattern)

    for pattern in CROSS_CUSTOMER_PATTERNS:
        if pattern.search(text):
            cross_customer = True
            matched.append(pattern.pattern)

    return InjectionCheckResult(
        injection_detected=injection_detected,
        cross_customer_request=cross_customer,
        matched_patterns=matched,
    )
