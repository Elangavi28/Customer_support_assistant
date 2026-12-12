"""Background fact extractor that turns a conversation turn into long-term memories.

Runs after the chat response is returned. Any LLM or JSON parsing error is
logged and ignored so fact extraction never breaks a customer reply.
"""

import json
import logging
from typing import Any
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.llm.base import LLMClient
from app.memory.long_term import save_fact
from app.services.prompts import EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

_OTHER_PERSON_MARKERS = (
    "my friend",
    "my brother",
    "my sister",
    "my wife",
    "my husband",
    "my colleague",
    "someone else",
    "another customer",
)


def parse_extracted_facts(raw_text: str) -> list[dict[str, str]]:
    """Parse a JSON array of {fact, key} items from LLM output; invalid JSON -> []."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    try:
        parsed = json.loads(cleaned)
    except Exception:
        return []

    if not isinstance(parsed, list):
        return []

    results: list[dict[str, str]] = []
    for item in parsed:
        if isinstance(item, str) and item.strip():
            fact_text = item.strip()
            results.append({"fact": fact_text, "key": fact_text})
        elif isinstance(item, dict):
            fact_text = str(item.get("fact", "")).strip()
            key_text = str(item.get("key", fact_text)).strip()
            if not fact_text:
                continue
            lower_fact = fact_text.lower()
            if any(marker in lower_fact for marker in _OTHER_PERSON_MARKERS):
                continue
            results.append({"fact": fact_text, "key": key_text or fact_text})
    return results


def extract_and_save_facts(
    db: Session,
    llm_client: LLMClient,
    user_id: int,
    session_id: str,
    user_text_redacted: str,
    assistant_text_redacted: str,
) -> list[str]:
    """Ask the LLM to extract user facts from a turn and persist them."""
    try:
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"User message: {user_text_redacted}\n"
                    f"Assistant reply: {assistant_text_redacted}"
                ),
            }
        ]
        response = llm_client.chat(system=EXTRACTION_PROMPT, messages=messages, tools=None)
        facts = parse_extracted_facts(response.content)
        saved: list[str] = []
        for item in facts:
            save_fact(
                db=db,
                user_id=user_id,
                fact=item["fact"],
                normalized_key=item["key"],
                source_session_id=session_id,
            )
            saved.append(item["fact"])
        return saved
    except Exception as exc:
        logger.warning("Background fact extraction failed (%s); skipping.", exc)
        return []


def run_extraction_background(
    llm_client: LLMClient,
    user_id: int,
    session_id: str,
    user_text_redacted: str,
    assistant_text_redacted: str,
) -> None:
    """BackgroundTasks entrypoint that opens and closes its own DB session."""
    db = SessionLocal()
    try:
        extract_and_save_facts(
            db=db,
            llm_client=llm_client,
            user_id=user_id,
            session_id=session_id,
            user_text_redacted=user_text_redacted,
            assistant_text_redacted=assistant_text_redacted,
        )
    finally:
        db.close()
