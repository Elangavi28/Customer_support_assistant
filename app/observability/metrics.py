"""Prometheus counters and latency histogram for the support chatbot API."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

requests_total = Counter(
    "requests_total",
    "Total number of /chat requests processed",
)

llm_retries_total = Counter(
    "llm_retries_total",
    "Total number of LLM call retries after transient failures",
)

guardrail_blocks_total = Counter(
    "guardrail_blocks_total",
    "Total number of requests or outputs flagged/blocked by guardrails",
    ["type"],
)

budget_exceeded_total = Counter(
    "budget_exceeded_total",
    "Total number of requests rejected due to daily token cap",
)

idempotent_replays_total = Counter(
    "idempotent_replays_total",
    "Total number of responses served from idempotency cache",
)

request_latency_seconds = Histogram(
    "request_latency_seconds",
    "End-to-end latency of /chat requests in seconds",
)


def render_metrics() -> tuple[bytes, str]:
    """Return serialized Prometheus metrics and the appropriate content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
