# Scaling Notes (Not Implemented)

> **Note:** Everything described below is an architectural note for future growth. None of these changes are implemented in the current single-node learning project.

## Current Bottlenecks
1. **Free-tier LLM rate limits:** `LLM_MIN_SECONDS_BETWEEN_CALLS=2` intentionally throttles requests to stay within Groq and Gemini free tiers.
2. **LLM network latency:** Synchronous tool-calling loops block the FastAPI worker thread while waiting on external completions.
3. **SQLite write lock:** SQLite allows only one writer at a time, which will contend under concurrent `/chat` traffic and background fact extraction.

## What Would Change for Higher Traffic
- **Database:** Replace SQLite with managed **PostgreSQL** and connection pooling (e.g., PgBouncer) to support concurrent writes.
- **Cache & Coordination:** Move from local Redis to **managed Redis** with persistence and replication for rate limits, idempotency locks, and session windows.
- **Background Extraction:** Offload `BackgroundTasks` fact extraction to a dedicated **worker queue** (such as Celery, RQ, or Dramatiq) so API workers stay focused on serving `/chat`.
- **Vector Store:** Replace local in-process FAISS files with a **dedicated vector database** (such as pgvector, Qdrant, or Pinecone) so multiple API replicas share one live index.
