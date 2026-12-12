"""Knowledge base loader and text chunker.

Reads markdown and text files from data/kb and splits them into overlapping
character chunks while preserving each chunk's source filename.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass
class KBChunk:
    """A single chunk of knowledge base text with its source filename."""

    chunk_id: int
    source: str
    text: str


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into chunks of roughly chunk_size characters with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def load_kb_chunks(
    kb_dir: Path, chunk_size: int = 500, overlap: int = 80
) -> list[KBChunk]:
    """Load all .md and .txt files in kb_dir and return KBChunk objects."""
    if not kb_dir.exists():
        return []

    files = sorted(
        p for p in kb_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    all_chunks: list[KBChunk] = []
    next_id = 0
    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        pieces = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
        for piece in pieces:
            all_chunks.append(KBChunk(chunk_id=next_id, source=file_path.name, text=piece))
            next_id += 1
    return all_chunks


def compute_kb_hash(kb_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash of all KB filenames and contents."""
    hasher = hashlib.sha256()
    if not kb_dir.exists():
        return hasher.hexdigest()

    files = sorted(
        p for p in kb_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    for file_path in files:
        hasher.update(file_path.name.encode("utf-8"))
        hasher.update(file_path.read_bytes())
    return hasher.hexdigest()
