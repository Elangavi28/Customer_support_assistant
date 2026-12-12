"""Tests for PII detection and redaction (email, phone, Luhn card, Aadhaar)."""

from app.guardrails.pii import is_luhn_valid, redact_pii


def test_redact_email_and_phone():
    """Emails and phone numbers are redacted and reported in found_types."""
    text = "Contact me at alice@example.com or 415-555-0199."
    redacted, found = redact_pii(text)
    assert "alice@example.com" not in redacted
    assert "415-555-0199" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert found == ["email", "phone"]


def test_redact_luhn_valid_card_only():
    """Luhn-valid card numbers are redacted; invalid 16-digit numbers are not."""
    valid_card = "4532015112830366"
    invalid_card = "4532015112830367"
    assert is_luhn_valid(valid_card) is True
    assert is_luhn_valid(invalid_card) is False

    redacted_valid, found_valid = redact_pii(f"Card: {valid_card}")
    assert "[REDACTED_CARD]" in redacted_valid
    assert "card" in found_valid

    redacted_invalid, found_invalid = redact_pii(f"Ref: {invalid_card}")
    assert invalid_card in redacted_invalid
    assert "card" not in found_invalid


def test_redact_aadhaar_like_number():
    """12-digit Aadhaar-like numbers are redacted."""
    redacted, found = redact_pii("ID is 1234 5678 9012 for verification.")
    assert "1234 5678 9012" not in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert found == ["aadhaar"]
