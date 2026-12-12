"""PII detection and redaction for emails, phones, Luhn-valid cards, and Aadhaar-like IDs.

Redacts sensitive data before text is stored in SQLite/Redis, logged,
traced, or sent to any external LLM provider.
"""

import re

from app.observability.tracing import trace

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")


def is_luhn_valid(number_str: str) -> bool:
    """Return True if the digits in number_str pass the Luhn checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False

    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


@trace("guardrail.pii", run_type="chain")
def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact PII from text and return (redacted_text, sorted_found_types)."""
    found: set[str] = set()
    redacted = text

    def _replace_email(match: re.Match) -> str:
        found.add("email")
        return "[REDACTED_EMAIL]"

    redacted = EMAIL_RE.sub(_replace_email, redacted)

    def _replace_card(match: re.Match) -> str:
        candidate = match.group(0)
        if is_luhn_valid(candidate):
            found.add("card")
            return "[REDACTED_CARD]"
        return candidate

    redacted = CARD_CANDIDATE_RE.sub(_replace_card, redacted)

    def _replace_aadhaar(match: re.Match) -> str:
        found.add("aadhaar")
        return "[REDACTED_AADHAAR]"

    redacted = AADHAAR_RE.sub(_replace_aadhaar, redacted)

    def _replace_phone(match: re.Match) -> str:
        found.add("phone")
        return "[REDACTED_PHONE]"

    redacted = PHONE_RE.sub(_replace_phone, redacted)

    return redacted, sorted(found)
