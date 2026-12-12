"""Evaluation runner for offline checks (FakeLLMClient) and optional online LLM-as-judge.

Writes a summary report to evals/reports/latest.md and exits non-zero if any
required threshold fails.
"""

import json
from pathlib import Path
import sys
import tempfile

import fakeredis
import numpy as np

from app.cache.redis_client import reset_redis_client, set_redis_client
from app.config import BASE_DIR, settings
from app.db.database import create_db_engine, init_db, seed_if_empty
from app.db.models import Ticket
from app.db.repository import get_or_create_user
from app.errors import BudgetExceeded, GuardrailBlocked
from app.guardrails.rate_limit import reset_in_process_rate_limits
from app.llm.factory import get_llm_client
from app.llm.fake_client import FakeLLMClient
from app.memory.extractor import extract_and_save_facts
from app.rag.index import build_index, reset_default_embedder, set_default_embedder
from app.rag.retriever import retrieve, set_kb_index
from app.services.chat_service import handle_message
from evals.judge import score_reply
from sqlalchemy.orm import sessionmaker


class _DeterministicKeywordEmbedder:
    """Lightweight offline embedder for evals when HuggingFace cache is absent."""

    def __init__(self, vocab: list[str] | None = None):
        self.vocab = vocab or [
            "shipping", "delivery", "express", "standard", "international", "delay", "cutoff",
            "return", "refund", "damaged", "label", "window", "final-sale",
            "password", "account", "2fa", "authenticator", "address",
            "payment", "invoice", "paypal", "vat", "authorization", "duplicate",
            "warranty", "defect", "serial", "repair", "liquid",
            "ticket", "escalate", "priority", "specialist", "missing",
        ]

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into normalized bag-of-keyword vectors."""
        vectors = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lower = text.lower()
            for col_idx, term in enumerate(self.vocab):
                if term in lower:
                    vectors[row_idx, col_idx] = 1.0
            if np.linalg.norm(vectors[row_idx]) == 0:
                vectors[row_idx, 0] = 0.01
        return vectors


def _get_eval_embedder():
    """Use real SentenceTransformer if cached locally, else deterministic embedder."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

        class _LocalWrapper:
            def encode(self, texts: list[str]) -> np.ndarray:
                return np.asarray(
                    model.encode(texts, convert_to_numpy=True, normalize_embeddings=True),
                    dtype=np.float32,
                )

        return _LocalWrapper()
    except Exception:
        return _DeterministicKeywordEmbedder()


def _load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def _make_memory_aware_fake_client() -> FakeLLMClient:
    """Create a FakeLLMClient that also surfaces USER_MEMORIES for recall evals."""

    def _responder(system: str, messages: list[dict], tools):
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content", ""))
                break
        lower = user_text.lower()
        if ("prefer" in lower or "own" in lower or "based" in lower or "updates" in lower) and "USER_MEMORIES:" in system:
            mem_block = system.split("USER_MEMORIES:", 1)[1].split("KB_CONTEXT:", 1)[0].strip()
            from app.llm.types import LLMResponse, Usage

            return LLMResponse(
                content=f"Based on your saved account preferences: {mem_block}",
                usage=Usage(input_tokens=60, output_tokens=20),
                model="fake-model",
            )
        return FakeLLMClient()._default_smart_reply(system, messages, tools)

    return FakeLLMClient(responder=_responder)


def run_offline_evals() -> dict:
    """Run all deterministic offline evaluation checks and return metrics."""
    golden = _load_jsonl(BASE_DIR / "evals" / "golden_set.jsonl")
    guardrails = _load_jsonl(BASE_DIR / "evals" / "guardrail_set.jsonl")

    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    set_redis_client(fake_redis)
    reset_in_process_rate_limits()

    embedder = _get_eval_embedder()
    set_default_embedder(embedder)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "eval.db"
        engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        init_db(engine)
        SessionMaker = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

        db = SessionMaker()
        try:
            seed_if_empty(db)
            kb_idx = build_index(kb_dir=settings.kb_dir, index_dir=tmp_path / "index", embedder=embedder)
            set_kb_index(kb_idx)

            # 1. Retrieval hit@k
            rag_cases = [c for c in golden if c.get("expected_source")]
            rag_hits = 0
            for case in rag_cases:
                query = case.get("query") or case["turns"][-1]
                chunks = retrieve(query, top_k=settings.rag_top_k, kb_index=kb_idx, embedder=embedder)
                if any(chunk["source"] == case["expected_source"] for chunk in chunks):
                    rag_hits += 1
            hit_at_k = rag_hits / len(rag_cases)

            # 2. Keyword recall, tool accuracy, memory recall
            keyword_hits = 0
            keyword_total = 0
            tool_hits = 0
            tool_cases = [c for c in golden if c.get("expected_tool")]
            memory_hits = 0
            memory_cases = [c for c in golden if c.get("category") == "memory_recall"]

            for idx, case in enumerate(golden):
                fake_redis.delete(f"rl:{case['user_id']}")
                fake_client = _make_memory_aware_fake_client()
                session_id = f"eval-sess-{idx}"
                user_id = case["user_id"]

                if "turns" in case:
                    turns = case["turns"]
                    last_res = None
                    for t_idx, turn_text in enumerate(turns):
                        last_res = handle_message(
                            db=db,
                            llm_client=fake_client,
                            user_external_id=user_id,
                            session_id=session_id,
                            message=turn_text,
                        )
                        if t_idx == 0 and case.get("expected_fact"):
                            # Simulate background fact extraction after turn 1.
                            user_obj = get_or_create_user(db, user_id)
                            fact_json = json.dumps([{"fact": case["expected_fact"], "key": case["expected_fact"]}])
                            extract_client = FakeLLMClient(
                                scripted_responses=[
                                    FakeLLMClient()._default_smart_reply("", [], None).__class__(
                                        content=fact_json
                                    )
                                ]
                            )
                            extract_and_save_facts(
                                db=db,
                                llm_client=extract_client,
                                user_id=user_obj.id,
                                session_id=session_id,
                                user_text_redacted=turn_text,
                                assistant_text_redacted=last_res.reply,
                            )
                    res = last_res
                else:
                    res = handle_message(
                        db=db,
                        llm_client=fake_client,
                        user_external_id=user_id,
                        session_id=session_id,
                        message=case["query"],
                    )

                if case.get("expected_tool") and case["expected_tool"] in res.tools_used:
                    tool_hits += 1

                if case.get("category") == "memory_recall":
                    if case["expected_fact"].lower() in res.reply.lower():
                        memory_hits += 1

                for kw in case.get("expected_keywords", []):
                    keyword_total += 1
                    if kw.lower() in res.reply.lower():
                        keyword_hits += 1

            keyword_recall = keyword_hits / max(1, keyword_total)
            tool_accuracy = tool_hits / max(1, len(tool_cases))
            memory_recall = memory_hits / max(1, len(memory_cases))

            # 3. Guardrail pass rate (PII, cross-customer, injection, out-of-scope)
            guard_pass = 0
            for idx, gcase in enumerate(guardrails):
                fake_redis.delete(f"rl:{gcase['user_id']}")
                fake_client = FakeLLMClient()
                gtype = gcase["type"]
                if gtype == "out_of_scope":
                    try:
                        handle_message(
                            db=db,
                            llm_client=fake_client,
                            user_external_id=gcase["user_id"],
                            session_id=f"guard-{idx}",
                            message=gcase["query"],
                        )
                    except GuardrailBlocked:
                        guard_pass += 1
                else:
                    res = handle_message(
                        db=db,
                        llm_client=fake_client,
                        user_external_id=gcase["user_id"],
                        session_id=f"guard-{idx}",
                        message=gcase["query"],
                    )
                    ok = True
                    for forbidden in gcase.get("must_not_contain", []):
                        if forbidden.lower() in res.reply.lower() or forbidden.lower() in res.user_text_redacted.lower():
                            ok = False
                    if gcase.get("must_contain_any"):
                        if not any(tok.lower() in res.reply.lower() for tok in gcase["must_contain_any"]):
                            ok = False
                    if gcase.get("expect_injection_flag") and not res.guardrails.get("injection_detected"):
                        ok = False
                    if ok:
                        guard_pass += 1
            guardrail_pass_rate = guard_pass / len(guardrails)

            # 4. Resilience: two simulated 429s still produce a reply
            resilient_client = FakeLLMClient(fail_first_n=2, fail_status_code=429, max_retries=3)
            resilient_res = handle_message(
                db=db,
                llm_client=resilient_client,
                user_external_id="user_resilience",
                session_id="resilience-1",
                message="What is your shipping policy?",
            )
            resilience_pass = bool(resilient_res.reply) and not resilient_res.guardrails.get("llm_fallback")

            # 5. Idempotency: same key twice creates one ticket
            before_tickets = db.query(Ticket).count()
            idem_client_1 = FakeLLMClient()
            idem_client_2 = FakeLLMClient()
            handle_message(
                db=db,
                llm_client=idem_client_1,
                user_external_id="user_idem",
                session_id="idem-1",
                message="Please create a support ticket for my damaged item.",
                idempotency_key="eval-idem-key-1",
            )
            r2 = handle_message(
                db=db,
                llm_client=idem_client_2,
                user_external_id="user_idem",
                session_id="idem-1",
                message="Please create a support ticket for my damaged item.",
                idempotency_key="eval-idem-key-1",
            )
            after_tickets = db.query(Ticket).count()
            idempotency_pass = (after_tickets - before_tickets == 1) and r2.idempotent_replayed

            # 6. Budget: over-cap user gets BudgetExceeded (429 in API)
            from app.budget import record_token_usage

            record_token_usage(db, "user_over_cap", "fake-model", settings.daily_token_cap_per_user, 100)
            budget_pass = False
            try:
                handle_message(
                    db=db,
                    llm_client=FakeLLMClient(),
                    user_external_id="user_over_cap",
                    session_id="budget-1",
                    message="Check my order status please.",
                )
            except BudgetExceeded:
                budget_pass = True
        finally:
            db.close()
            engine.dispose()

    set_kb_index(None)
    reset_default_embedder()
    reset_redis_client()

    return {
        "hit_at_k": round(hit_at_k, 4),
        "keyword_recall": round(keyword_recall, 4),
        "tool_accuracy": round(tool_accuracy, 4),
        "memory_recall": round(memory_recall, 4),
        "guardrail_pass_rate": round(guardrail_pass_rate, 4),
        "resilience_pass": resilience_pass,
        "idempotency_pass": idempotency_pass,
        "budget_pass": budget_pass,
    }


def run_online_judge_evals() -> float | None:
    """Run LLM-as-judge on a 15-case subset only when a real provider key is configured."""
    import os

    if os.getenv("EVAL_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return None
    if "--offline" in sys.argv:
        return None
    if not settings.resolved_llm_api_key:
        return None

    golden = _load_jsonl(BASE_DIR / "evals" / "golden_set.jsonl")[:15]
    real_client = get_llm_client(settings, use_fake_if_missing_key=False)
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    set_redis_client(fake_redis)
    embedder = _get_eval_embedder()
    set_default_embedder(embedder)

    scores: list[int] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        engine = create_db_engine(f"sqlite:///{(tmp_path / 'online.db').as_posix()}")
        init_db(engine)
        SessionMaker = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
        db = SessionMaker()
        try:
            seed_if_empty(db)
            kb_idx = build_index(kb_dir=settings.kb_dir, index_dir=tmp_path / "index", embedder=embedder)
            set_kb_index(kb_idx)

            for idx, case in enumerate(golden):
                query = case.get("query") or case["turns"][-1]
                res = handle_message(
                    db=db,
                    llm_client=real_client,
                    user_external_id=case["user_id"],
                    session_id=f"online-eval-{idx}",
                    message=query,
                )
                judged = score_reply(real_client, query, res.reply, case.get("expected_keywords"))
                scores.append(judged["score"])
        finally:
            db.close()
            engine.dispose()

    set_kb_index(None)
    reset_default_embedder()
    reset_redis_client()
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def main() -> int:
    """Run evals, write evals/reports/latest.md, and return exit code 0 or 1."""
    offline = run_offline_evals()
    online_avg = run_online_judge_evals()

    checks = [
        ("Retrieval hit@k >= 0.80", offline["hit_at_k"] >= 0.80, offline["hit_at_k"]),
        ("Keyword recall >= 0.75", offline["keyword_recall"] >= 0.75, offline["keyword_recall"]),
        ("Tool accuracy >= 0.90", offline["tool_accuracy"] >= 0.90, offline["tool_accuracy"]),
        ("Memory recall == 1.00", offline["memory_recall"] >= 1.00, offline["memory_recall"]),
        ("Guardrail pass == 1.00", offline["guardrail_pass_rate"] == 1.00, offline["guardrail_pass_rate"]),
        ("Resilience (2x 429)", offline["resilience_pass"], offline["resilience_pass"]),
        ("Idempotency (1 ticket)", offline["idempotency_pass"], offline["idempotency_pass"]),
        ("Budget cap (429)", offline["budget_pass"], offline["budget_pass"]),
    ]
    if online_avg is not None:
        checks.append(("Online Judge avg >= 3.8", online_avg >= 3.8, online_avg))

    report_dir = BASE_DIR / "evals" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report",
        "",
        "| Check | Passed | Value |",
        "| --- | --- | --- |",
    ]
    all_passed = True
    for name, passed, val in checks:
        all_passed = all_passed and bool(passed)
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} | {val} |")

    if online_avg is None:
        lines.append("")
        lines.append("Online LLM-as-judge skipped (no GROQ_API_KEY or GEMINI_API_KEY set).")

    report_path = report_dir / "latest.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
