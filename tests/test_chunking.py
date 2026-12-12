"""Tests for knowledge base chunking and hash calculation."""

from pathlib import Path
import pytest

from app.rag.loader import chunk_text, compute_kb_hash, load_kb_chunks


def test_chunk_text_overlap_and_size():
    """Chunking produces overlapping pieces bounded by chunk_size."""
    text = "A" * 1000
    chunks = chunk_text(text, chunk_size=500, overlap=80)
    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500


def test_chunk_text_empty_returns_empty_list():
    """Whitespace-only text produces no chunks."""
    assert chunk_text("   \n  ") == []


def test_chunk_text_invalid_args():
    """Invalid chunk_size or overlap raises ValueError."""
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, overlap=100)


def test_load_kb_chunks_preserves_source(tmp_path: Path):
    """Loaded chunks keep their source filename."""
    (tmp_path / "shipping.md").write_text("Standard shipping takes 3 to 5 business days.", encoding="utf-8")
    chunks = load_kb_chunks(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].source == "shipping.md"


def test_compute_kb_hash_changes_on_edit(tmp_path: Path):
    """KB hash changes when a KB file is modified."""
    f = tmp_path / "returns.md"
    f.write_text("30 days", encoding="utf-8")
    h1 = compute_kb_hash(tmp_path)
    f.write_text("60 days", encoding="utf-8")
    h2 = compute_kb_hash(tmp_path)
    assert h1 != h2
