"""Tests for FAISS index auto-rebuild and Redis-cached retrieval."""

from pathlib import Path

from app.cache.keys import rag_cache_key
from app.rag.index import load_or_build_index
from app.rag.retriever import retrieve
from tests.conftest import FakeEmbedder


def test_retriever_returns_relevant_source_and_caches_in_redis(kb_index, fake_redis):
    """retrieve() returns top-k chunks with source and score and caches in Redis."""
    idx, embedder = kb_index
    results = retrieve("How long does standard shipping take?", top_k=2, kb_index=idx, embedder=embedder)
    assert len(results) == 2
    assert any(r["source"] == "shipping.md" for r in results)
    assert "score" in results[0]

    cache_key = rag_cache_key("How long does standard shipping take?::k=2")
    assert fake_redis.get(cache_key) is not None


def test_index_rebuilds_when_kb_hash_changes(tmp_path: Path):
    """load_or_build_index() rebuilds automatically when KB files change."""
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "shipping.md").write_text("Shipping takes 3 days.", encoding="utf-8")
    index_dir = tmp_path / "index"
    embedder = FakeEmbedder()

    idx1 = load_or_build_index(kb_dir=kb_dir, index_dir=index_dir, embedder=embedder)
    (kb_dir / "shipping.md").write_text("Shipping takes 2 days.", encoding="utf-8")
    idx2 = load_or_build_index(kb_dir=kb_dir, index_dir=index_dir, embedder=embedder)

    assert idx1.kb_hash != idx2.kb_hash
    assert "2 days" in idx2.chunks[0].text
