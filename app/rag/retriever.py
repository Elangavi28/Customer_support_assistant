"""Top-k FAQ retriever backed by FAISS and optional Redis result caching.

Caches retrieval results by normalized query hash for CACHE_TTL_SECONDS so
repeated FAQ questions skip embedding and vector search.
"""

import json
import logging
from typing import Any
import numpy as np

from app.cache.keys import rag_cache_key
from app.cache.redis_client import get_redis
from app.config import settings
from app.observability.tracing import trace
from app.rag.index import Embedder, KBIndex, get_default_embedder, load_or_build_index

logger = logging.getLogger(__name__)

_cached_kb_index: KBIndex | None = None


def set_kb_index(kb_index: KBIndex | None) -> None:
    """Set or clear the in-process KBIndex (useful for startup and tests)."""
    global _cached_kb_index
    _cached_kb_index = kb_index


def get_kb_index(embedder: Embedder | None = None) -> KBIndex:
    """Return the active KBIndex, loading or building it on first use."""
    global _cached_kb_index
    if _cached_kb_index is None:
        _cached_kb_index = load_or_build_index(embedder=embedder)
    return _cached_kb_index


@trace("rag.retrieve", run_type="retriever")
def retrieve(
    query: str,
    top_k: int | None = None,
    kb_index: KBIndex | None = None,
    embedder: Embedder | None = None,
) -> list[dict[str, Any]]:
    """Search the FAQ knowledge base and return top-k chunks with source and score."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    k = top_k if top_k is not None else settings.rag_top_k
    cache_key = rag_cache_key(f"{cleaned_query}::k={k}")

    redis_client = get_redis()
    if redis_client is not None:
        try:
            cached = redis_client.get(cache_key)
            if cached:
                return json.loads(cached)
        except Exception as exc:
            logger.warning("Redis RAG cache read failed (%s); continuing.", exc)

    active_index = kb_index or get_kb_index(embedder=embedder)
    if not active_index.chunks or active_index.index.ntotal == 0:
        return []

    emb = embedder or get_default_embedder()
    q_vec = emb.encode([cleaned_query])
    norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    q_vec = np.asarray(q_vec / norm, dtype=np.float32)

    actual_k = min(k, len(active_index.chunks))
    scores, indices = active_index.index.search(q_vec, actual_k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(active_index.chunks):
            continue
        chunk = active_index.chunks[idx]
        results.append(
            {
                "text": chunk.text,
                "source": chunk.source,
                "score": round(float(score), 4),
            }
        )

    if redis_client is not None:
        try:
            redis_client.setex(cache_key, settings.cache_ttl_seconds, json.dumps(results))
        except Exception as exc:
            logger.warning("Redis RAG cache write failed (%s); continuing.", exc)

    return results
