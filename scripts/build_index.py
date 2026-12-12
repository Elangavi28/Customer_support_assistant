"""CLI script to build or rebuild the FAISS knowledge-base index."""

from app.rag.index import build_index


def main() -> None:
    """Build the FAISS index from data/kb and print the chunk count."""
    kb_index = build_index()
    print(f"Built FAISS index with {len(kb_index.chunks)} chunks (hash={kb_index.kb_hash[:12]}).")


if __name__ == "__main__":
    main()
