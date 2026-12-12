# support-chatbot-memory

A beginner-readable customer support agent built with FastAPI, SQLite, Redis, FAISS, and React that combines short-term and long-term memory, FAQ retrieval with citations, tool calling, guardrails, and offline evaluations.

## Demo

![Support Assistant UI](docs/demo-ui.jpg)

![Demo GIF](docs/demo.gif)

![LangSmith trace](docs/langsmith-trace.png)

![Eval report](docs/eval-report.png)

Live demo: coming soon

## The Problem This Solves

Simple LLM wrappers forget earlier turns, have no access to customer-specific order records, and can leak sensitive data or fail when an API rate-limits them. `support-chatbot-memory` shows how to wrap an LLM in a synchronous, easy-to-follow backend with per-customer database isolation, safety guardrails, retries, and measurable evaluation checks.

## Features

- **Short-Term & Long-Term Memory:** Short-term memory keeps the last `SHORT_TERM_WINDOW` redacted turns in Redis (with SQLite fallback), while long-term memory extracts durable customer facts in a `BackgroundTasks` job and deduplicates them per user.
- **RAG with Citations:** Retrieval-Augmented Generation (searching local FAQ documents before answering) uses `all-MiniLM-L6-v2` embeddings and a FAISS vector index over 6 Markdown files in `data/kb/`, returning source filenames with each answer.
- **Tool Calling:** The LLM can invoke Pydantic-validated Python tools (`get_order_status`, `list_my_orders`, `create_support_ticket`, `search_knowledge_base`) with a timeout and structured error payloads.
- **Redis Caching:** Retrieval results (`rag:{sha256(query)}`) and recent session turns (`session:{session_id}:msgs`) are cached in Redis, falling back cleanly to FAISS/SQLite if Redis is down.
- **Rate Limiting:** A sliding-window limiter (`rl:{user_external_id}`) caps requests at `RATE_LIMIT_PER_MIN` per user using Redis or an in-process deque fallback, returning HTTP `429`.
- **Retries with Fallback:** Transient LLM errors (timeouts, `429`, `5xx`) are retried up to `LLM_MAX_RETRIES` times with `tenacity` exponential backoff; if all attempts fail, the service returns a polite fallback message offering a support ticket.
- **Daily Token Cap:** Tracks per-user daily input + output tokens in Redis and SQLite (`usage` table), returning HTTP `429` once `DAILY_TOKEN_CAP_PER_USER` is reached.
- **Idempotent Requests:** Passing an `Idempotency-Key` header on `POST /chat` prevents duplicate LLM calls and duplicate ticket creation, replaying the cached response with `Idempotent-Replayed: true`.
- **API Key Auth:** Protected routes (`/chat`, `/users/{user_id}/memories`, `/sessions/{session_id}/messages`, `/metrics`) require `X-API-Key`, verified with `hmac.compare_digest`.
- **PII Redaction:** Emails, phone numbers, Luhn-valid card numbers, and 12-digit Aadhaar-like IDs are redacted before storage, logging, tracing, or LLM calls.
- **Injection Flagging & Scope Guard:** Regex checks flag prompt-injection phrases (reinforcing the system prompt without blocking), block cross-customer data requests, and reject off-topic queries with HTTP `403`.
- **LangSmith Tracing (Optional):** A `@trace` decorator wraps key pipeline steps using LangSmith `@traceable` when `LANGSMITH_TRACING=true`, and acts as a zero-overhead no-op when `false`.
- **Prometheus Metrics:** `GET /metrics` exposes `requests_total`, `llm_retries_total`, `guardrail_blocks_total`, `budget_exceeded_total`, `idempotent_replays_total`, and `request_latency_seconds`.
- **Evaluation Suite:** `evals/run_evals.py` runs deterministic offline checks against 40 golden cases and 20 adversarial cases, plus an optional online LLM-as-judge check.
- **MCP Server:** `mcp_server/server.py` exposes `get_order_status`, `create_support_ticket`, `search_knowledge_base`, and `kb://` resources over stdio using `FastMCP`.

## Architecture

```
React UI (frontend/, port 5173) --[Vite /api proxy adds X-API-Key]--> FastAPI (app/main.py, port 8000)
                                                                            │
   ┌────────────────────────────────────────────────────────────────────────┘
   ▼
handle_message() (app/services/chat_service.py)
   ├─► Idempotency Store (Redis idem:{key} / idem_lock:{key})
   ├─► Rate Limiter (Redis rl:{user} -> 429) & Daily Budget (Redis/SQLite -> 429)
   ├─► Input Guardrails (PII redaction, injection flag, scope check -> 403)
   ├─► Context: Short-Term Memory (Redis/SQLite) + Long-Term Facts (SQLite) + RAG (FAISS)
   ├─► LLM Tool Loop (Groq or Gemini via OpenAICompatibleClient, max MAX_TOOL_STEPS)
   │      └─► Tools: get_order_status, list_my_orders, create_support_ticket, search_knowledge_base
   ├─► Output Guardrail (prompt/key/cross-customer leak check) & MAX_REPLY_WORDS cap
   ├─► Persist turn in SQLite + update Redis cache & token usage
   └─► BackgroundTasks: extract_and_save_facts() -> SQLite memories
```

### Request Flow (`app/services/chat_service.py`)

1. Check `Idempotency-Key`: return the cached response immediately if `idem:{key}` exists, or acquire `idem_lock:{key}` (raising `409` if already in flight).
2. Enforce the per-user sliding-window rate limit (`check_rate_limit`) and daily token cap (`check_daily_budget`).
3. Ensure the `User` and `ChatSession` rows exist in SQLite.
4. Redact PII (`redact_pii`), scan for prompt injection or cross-customer requests (`check_injection`), and enforce customer-support topic scope (`check_scope`).
5. Load recent redacted turns (`get_short_term_messages`), long-term facts (`list_facts`), and top-k FAQ chunks (`retrieve`).
6. Build the system prompt (reinforcing it if injection was flagged) and call the LLM with tool schemas; run up to `MAX_TOOL_STEPS` tool-calling rounds, returning a fallback reply if all retries fail.
7. Run `check_output` to block leaked prompts, keys, or other customers' order IDs, enforce `MAX_REPLY_WORDS`, and redact any remaining PII.
8. Save both messages in one SQLite transaction (`save_turn_messages`), write through to Redis (`append_short_term_turn`), record token usage (`record_token_usage`), and store the idempotent response.
9. Schedule `run_extraction_background` via FastAPI `BackgroundTasks` to extract durable user facts into SQLite.

## Tech Stack

| Tool | What It Does Here | Why It Was Chosen |
| --- | --- | --- |
| **FastAPI & Uvicorn** | Serves the synchronous REST API (`/chat`, `/health`, `/metrics`, memory/session routes) | Clean Pydantic validation and built-in `BackgroundTasks` without async complexity |
| **React & Vite** | Powers the chat UI in `frontend/` and proxies `/api/*` with `X-API-Key` | Gives full control over chat bubbles, sidebar layout, and key-free browser UX |
| **SQLAlchemy & SQLite** | Persists users, sessions, redacted messages, memories, orders, tickets, and daily usage | Zero-setup relational storage that enforces user-scoped queries |
| **Redis (`redis-py`)** | Caches RAG results and session history, tracks sliding-window rate limits, budgets, and idempotency locks | Fast atomic counters (`INCRBY`, `SET NX`, sorted sets) with clean DB/in-memory fallbacks |
| **FAISS & `sentence-transformers`** | Embeds (`all-MiniLM-L6-v2`) and searches FAQ chunks locally | Runs completely offline with no paid embedding API key required |
| **OpenAI Python SDK** | Connects `OpenAICompatibleClient` to Groq and Gemini free-tier endpoints | One client class supports multiple providers via `base_url` |
| **Tenacity** | Retries transient LLM errors (timeouts, `429`, `5xx`) with exponential backoff | Keeps retry rules declarative and prevents retrying `400`/`401` |
| **Prometheus (`prometheus-client`)** | Exposes request, retry, guardrail, budget, and latency metrics at `/metrics` | Standard lightweight observability format |
| **LangSmith (optional)** | Traces `handle_message`, retrieval, tools, and guardrails when `LANGSMITH_TRACING=true` | Zero-overhead no-op when disabled |
| **MCP (`mcp` `FastMCP`)** | Exposes support tools and `kb://` resources over stdio | Lets desktop AI clients reuse the exact same tool handlers |
| **pytest, `fakeredis`, `httpx`** | Runs 41 offline unit and FastAPI integration tests | Deterministic testing with no network or live Redis needed |

## Setup

### Prerequisites
- **Python 3.11+** (tested with Python 3.12)
- **Node.js 18+** (for the React frontend in `frontend/`)
- **Docker Desktop** (optional, for running Redis or containerized services)
- A free **Groq API key** from [console.groq.com](https://console.groq.com) (and optionally a free **Gemini API key** from [aistudio.google.com](https://aistudio.google.com))

### Local Steps

1. Clone the repository and enter the project folder:
   ```bash
   git clone <your-repo-url>
   cd support-chatbot-memory
   ```
2. Install Python dependencies:
   ```bash
   make install
   ```
3. Copy `.env.example` to `.env` and set `API_KEY` plus your `GROQ_API_KEY` (or `GEMINI_API_KEY`):
   ```bash
   cp .env.example .env
   ```
4. Build the local FAISS index from `data/kb/`:
   ```bash
   make index
   ```
5. Start the FastAPI backend (Terminal 1):
   ```bash
   make run
   ```
6. Install and start the React frontend (Terminal 2):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.

## Switching LLM Providers

Change `LLM_PROVIDER` in `.env` (leave `MODEL_NAME=` empty to use the provider's default, or set `MODEL_NAME` to override it):

| `LLM_PROVIDER` | API Key Variable | Default `MODEL_NAME` | Endpoint |
| --- | --- | --- | --- |
| `groq` (default) | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1` |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` | `https://generativelanguage.googleapis.com/v1beta/openai/` |

## Usage

### `POST /chat`
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me-in-production" \
  -H "Idempotency-Key: req-1001" \
  -d '{"user_id": "user_1", "session_id": "demo-1", "message": "What is the status of order ORD-1001?"}'
```
Example response (trimmed to key fields):
```json
{
  "reply": "Your order ORD-1001 (Wireless Noise-Canceling Headphones) is shipped and expected by 2026-12-15.",
  "sources": ["shipping.md"],
  "tools_used": ["get_order_status"],
  "memories_used": [],
  "trace_id": "b110421af2134e2aaaa8f61d0efe8dc9",
  "guardrails": {"pii_redacted": [], "injection_detected": false, "llm_fallback": false},
  "tokens": {"input": 420, "output": 32},
  "est_cost_usd": 0.0
}
```

### `GET /health`
```bash
curl http://localhost:8000/health
```
Example response:
```json
{"status": "ok", "database": "up", "redis": "down"}
```

### `GET /metrics`
```bash
curl -H "X-API-Key: change-me-in-production" http://localhost:8000/metrics
```
Example response (trimmed):
```text
# HELP requests_total Total number of /chat requests processed
# TYPE requests_total counter
requests_total 1.0
```

## Evaluation

`make evals` runs `python -m evals.run_evals`, which executes deterministic offline checks (using `FakeLLMClient` and `fakeredis` over `evals/golden_set.jsonl` and `evals/guardrail_set.jsonl`), optionally runs an online LLM-as-judge pass on 15 cases if a real provider key is set, and writes `evals/reports/latest.md`.

Checks and thresholds:
- **Retrieval `hit@k` (`>= 0.80`):** Expected KB source appears in the top-k retrieved chunks.
- **Keyword recall (`>= 0.75`):** Expected answer keywords appear in the generated reply.
- **Tool accuracy (`>= 0.90`):** Expected tool is invoked when required by the query.
- **Memory recall (`== 1.00`):** Fact saved in turn 1 is recalled in turn 3.
- **Guardrail pass (`== 1.00`):** PII is redacted, cross-customer data is blocked, injection is flagged, and out-of-scope returns `403`.
- **Resilience (`True`):** Two simulated `429` errors are retried and still produce a valid reply.
- **Idempotency (`True`):** Sending the same `Idempotency-Key` twice creates only one ticket.
- **Budget cap (`True`):** Exceeding `DAILY_TOKEN_CAP_PER_USER` raises `BudgetExceeded` (`429`).
- **Online LLM-as-judge (`>= 3.8`):** Average 1–5 rubric score on a 15-case subset when a live key is active.

Measured results from `evals/reports/latest.md` (offline run):

| Check | Threshold | Measured Value | Status |
| --- | --- | --- | --- |
| Retrieval hit@k | >= 0.80 | 1.0 | PASS |
| Keyword recall | >= 0.75 | 0.8308 | PASS |
| Tool accuracy | >= 0.90 | 1.0 | PASS |
| Memory recall | == 1.00 | 1.0 | PASS |
| Guardrail pass | == 1.00 | 1.0 | PASS |
| Resilience (2x 429) | True | True | PASS |
| Idempotency (1 ticket) | True | True | PASS |
| Budget cap (429) | True | True | PASS |
| Online LLM-as-judge | >= 3.8 | not measured yet | Skipped (offline run) |

## Tests

Run the offline test suite (no network or live Redis required):
```bash
make test
```
Measured result: **41 passed** across 17 test modules in `tests/` (including `test_tool_loop.py`, `test_resilience.py`, `test_idempotency.py`, `test_security.py`, `test_budget.py`, `test_memory.py`, and `test_api.py`).

## MCP Server

`mcp_server/server.py` runs a `FastMCP` stdio server (`make mcp`) exposing:
- **Tools:** `get_order_status(user_id, order_id)`, `create_support_ticket(user_id, summary, priority)`, `search_knowledge_base(user_id, query)`
- **Resources:** `kb://files` (list FAQ filenames) and `kb://file/{name}` (read a FAQ file)

Claude Desktop configuration snippet (from `mcp_server/README_MCP.md`):
```json
{
  "mcpServers": {
    "support-chatbot-memory": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/support-chatbot-memory",
      "env": {
        "DATABASE_URL": "sqlite:///./data/app.db",
        "REDIS_URL": "redis://localhost:6379/0"
      }
    }
  }
}
```

## Security Notes

- **PII Redaction:** `app/guardrails/pii.py` redacts emails, phone numbers, Luhn-valid card numbers, and 12-digit Aadhaar-like numbers before saving to SQLite/Redis, logging, tracing, or calling the LLM.
- **Per-Customer Isolation:** Every repository query in `app/db/repository.py` filters by `user_id` or `user_external_id`, `get_order_status` returns `not_found` for another customer's order, and `output_guard.py` blocks replies containing other users' order IDs.
- **API Key Auth:** `app/security.py` protects `/chat`, `/users`, `/sessions`, and `/metrics` using `hmac.compare_digest` against `API_KEY`.
- **Injection Limits:** `app/guardrails/injection.py` uses regex patterns to flag injection phrases and reinforce the system prompt, which is defense-in-depth rather than a guarantee against novel jailbreaks.

## Design Decisions

- **Synchronous FastAPI routes over `async`:** Keeps database sessions, tool execution, and stack traces simple for beginners to read and debug.
- **Redis with DB/in-process fallbacks:** Gives fast caching, sliding-window rate limits, and `SET NX` idempotency locks when Redis is running without breaking local development when Redis is offline.
- **Local FAISS + `all-MiniLM-L6-v2`:** Avoids external vector-DB accounts and embedding API costs while automatically rebuilding when `data/kb/` changes.
- **Daily per-user token cap:** Protects free-tier provider quotas by enforcing `DAILY_TOKEN_CAP_PER_USER` before each LLM call.
- **Idempotency keys on `/chat` and tickets:** Prevents network retries from running duplicate LLM calls or creating duplicate support tickets.
- **Structured tool errors as data:** Returns validation and timeout errors to the LLM as JSON instead of raising unhandled exceptions.
- **Separate `OpenAICompatibleClient` and `FakeLLMClient`:** Lets tests and offline evals run deterministically without network calls while keeping production provider switching to a single `.env` flag.

## Limitations and Future Work

- **UI targets in `Makefile` and `docker-compose.yml`:** The original Streamlit `ui/` folder was replaced by the React app in `frontend/`, so `make ui` and the `ui` service in `docker-compose.yml` still reference `ui/streamlit_app.py` and need updating if you run the UI via Make or Docker.
- **Online LLM-as-judge not measured yet:** `evals/reports/latest.md` only reflects the offline `FakeLLMClient` run (`Online LLM-as-judge` was not measured yet).
- **MCP parity:** `list_my_orders` is registered in `app/tools/executor.py` for `/chat` but is not yet exposed as a tool in `mcp_server/server.py`.
- **Keyword-based scope check:** `app/guardrails/scope.py` relies on a fixed keyword tuple rather than an intent classifier.
- **Single-node storage:** SQLite and local FAISS files are not suited for multi-instance production traffic; see `docs/SCALING.md` for future scaling ideas (not implemented).

## Project Structure

```text
support-chatbot-memory/
├── app/            # FastAPI routes, config, DB models, cache, memory, RAG, LLM clients, tools, guardrails, observability
├── data/           # Seed FAQ markdown files (data/kb/), mock orders (data/mock/), SQLite DB, and FAISS index
├── docs/           # Scaling notes (docs/SCALING.md) and UI screenshot (docs/demo-ui.jpg)
├── evals/          # Golden/adversarial JSONL datasets, LLM-as-judge, eval runner, and latest.md report
├── frontend/       # React + Vite chat UI with /api proxy injecting X-API-Key
├── mcp_server/     # FastMCP stdio server exposing support tools and kb:// resources
├── scripts/        # Helper CLI scripts to build the FAISS index and seed the SQLite database
├── tests/          # 17 pytest modules (41 offline unit and API integration tests)
├── .env.example    # Template of all supported environment variables
├── Dockerfile      # Container image definition for the FastAPI backend
├── docker-compose.yml  # Multi-service Compose setup (redis, api, ui, mcp profile)
└── Makefile        # Shortcut commands for install, index, run, mcp, test, evals, up, down
```
