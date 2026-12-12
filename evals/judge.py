"""LLM-as-judge scorer for online evaluation using a 1-5 rubric."""

import json
from typing import Any

from app.llm.base import LLMClient
from app.services.prompts import JUDGE_PROMPT


def score_reply(
    llm_client: LLMClient,
    query: str,
    reply: str,
    expected_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Score a chatbot reply from 1 to 5 using the configured LLMClient."""
    user_prompt = (
        f"Customer query: {query}\n"
        f"Assistant reply: {reply}\n"
        f"Expected key points: {expected_keywords or []}"
    )
    response = llm_client.chat(
        system=JUDGE_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        tools=None,
    )
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = "\n".join(
            line for line in raw.splitlines() if not line.strip().startswith("```")
        ).strip()
    try:
        parsed = json.loads(raw)
        score = int(parsed.get("score", 3))
        score = max(1, min(5, score))
        return {"score": score, "reason": str(parsed.get("reason", ""))}
    except Exception:
        return {"score": 3, "reason": "Could not parse judge JSON; defaulted to 3."}
