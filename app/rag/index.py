"""FAISS vector index builder and loader using local sentence-transformers.

Stores the FAISS index, chunk metadata, and a KB content hash in data/index/
so the index automatically rebuilds whenever any FAQ file changes.
"""

import json
import logging
from pathlib import Path
from typing import Protocol
import faiss
import numpy as np

from app.config import settings
from app.rag.loader import KBChunk, compute_kb_hash, load_kb_chunks

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Minimal protocol for text embedding models."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a 2D float32 numpy array."""


class LocalSentenceTransformerEmbedder:
    """Lazy-loading wrapper around sentence-transformers all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings for the given texts."""
        model = self._get_model()
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


_default_embedder: Embedder = LocalSentenceTransformerEmbedder()


def set_default_embedder(embedder: Embedder) -> None:
    """Override the shared embedder (useful for offline tests)."""
    global _default_embedder
    _default_embedder = embedder


def reset_default_embedder() -> None:
    """Restore the default LocalSentenceTransformerEmbedder."""
    global _default_embedder
    _default_embedder = LocalSentenceTransformerEmbedder()


def get_default_embedder() -> Embedder:
    """Return the shared local sentence-transformer embedder."""
    return _default_embedder


class KBIndex:
    """In-memory handle to a FAISS index and its corresponding KBChunk list."""

    def __init__(self, index: faiss.Index, chunks: list[KBChunk], kb_hash: str):
        self.index = index
        self.chunks = chunks
        self.kb_hash = kb_hash


def build_index(
    kb_dir: Path | None = None,
    index_dir: Path | None = None,
    embedder: Embedder | None = None,
) -> KBIndex:
    """Build a fresh FAISS inner-product index from KB files and save it to disk."""
    source_dir = kb_dir or settings.kb_dir
    target_dir = index_dir or settings.index_dir
    emb = embedder or get_default_embedder()

    target_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_kb_chunks(source_dir)
    kb_hash = compute_kb_hash(source_dir)

    if not chunks:
        empty_index = faiss.IndexFlatIP(384)
        faiss.write_index(empty_index, str(target_dir / "kb.faiss"))
        (target_dir / "chunks.json").write_text("[]", encoding="utf-8")
        (target_dir / "meta.json").write_text(
            json.dumps({"kb_hash": kb_hash}), encoding="utf-8"
        )
        return KBIndex(empty_index, [], kb_hash)

    texts = [chunk.text for chunk in chunks]
    vectors = emb.encode(texts)
    if vectors.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    # Ensure unit norm so IndexFlatIP computes cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = np.asarray(vectors / norms, dtype=np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(target_dir / "kb.faiss"))
    chunks_payload = [
        {"chunk_id": c.chunk_id, "source": c.source, "text": c.text} for c in chunks
    ]
    (target_dir / "chunks.json").write_text(
        json.dumps(chunks_payload, indent=2), encoding="utf-8"
    )
    (target_dir / "meta.json").write_text(
        json.dumps({"kb_hash": kb_hash}, indent=2), encoding="utf-8"
    )
    logger.info("Built FAISS index with %d chunks.", len(chunks))
    return KBIndex(index, chunks, kb_hash)


def load_or_build_index(
    kb_dir: Path | None = None,
    index_dir: Path | None = None,
    embedder: Embedder | None = None,
) -> KBIndex:
    """Load the saved FAISS index if its KB hash matches, otherwise rebuild it."""
    source_dir = kb_dir or settings.kb_dir
    target_dir = index_dir or settings.index_dir
    emb = embedder or get_default_embedder()

    faiss_path = target_dir / "kb.faiss"
    chunks_path = target_dir / "chunks.json"
    meta_path = target_dir / "meta.json"
    current_hash = compute_kb_hash(source_dir)

    if faiss_path.exists() and chunks_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("kb_hash") == current_hash:
                index = faiss.read_index(str(faiss_path))
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                chunks = [
                    KBChunk(
                        chunk_id=item["chunk_id"],
                        source=item["source"],
                        text=item["text"],
                    )
                    for item in raw_chunks
                ]
                return KBIndex(index, chunks, current_hash)
        except Exception as exc:
            logger.warning("Failed to load existing FAISS index (%s); rebuilding.", exc)

    return build_index(kb_dir=source_dir, index_dir=target_dir, embedder=emb)
