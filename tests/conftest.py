"""Shared pytest fixtures for isolated SQLite DB, fakeredis, and offline embeddings."""

from pathlib import Path
import fakeredis
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from app.cache.redis_client import reset_redis_client, set_redis_client
from app.config import settings
from app.db.database import create_db_engine, init_db, seed_if_empty
from app.guardrails.rate_limit import reset_in_process_rate_limits
from app.idempotency import reset_local_idempotency
from app.rag.index import build_index, reset_default_embedder, set_default_embedder
from app.rag.retriever import set_kb_index


class FakeEmbedder:
    """Fast deterministic keyword-based embedder for offline tests."""

    VOCAB = [
        "shipping", "delivery", "express", "standard", "delay",
        "return", "refund", "damaged", "warranty", "defect",
        "password", "account", "2fa", "payment", "invoice", "ticket", "escalate",
    ]

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into unit-normalized float32 vectors."""
        vecs = np.zeros((len(texts), len(self.VOCAB)), dtype=np.float32)
        for i, text in enumerate(texts):
            lower = text.lower()
            for j, term in enumerate(self.VOCAB):
                if term in lower:
                    vecs[i, j] = 1.0
            if np.linalg.norm(vecs[i]) == 0:
                vecs[i, 0] = 0.01
        return vecs


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide a fresh seeded SQLite session per test."""
    db_file = tmp_path / "test.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    SessionMaker = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    session = SessionMaker()
    seed_if_empty(session)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def fake_redis():
    """Provide an isolated fakeredis client wired into app.cache.redis_client."""
    client = fakeredis.FakeRedis(decode_responses=True)
    set_redis_client(client)
    reset_in_process_rate_limits()
    reset_local_idempotency()
    try:
        yield client
    finally:
        reset_redis_client()
        reset_in_process_rate_limits()
        reset_local_idempotency()


@pytest.fixture()
def kb_index(tmp_path: Path):
    """Build a temporary FAISS index using FakeEmbedder and wire it into retriever."""
    embedder = FakeEmbedder()
    set_default_embedder(embedder)
    idx = build_index(kb_dir=settings.kb_dir, index_dir=tmp_path / "index", embedder=embedder)
    set_kb_index(idx)
    try:
        yield idx, embedder
    finally:
        set_kb_index(None)
        reset_default_embedder()
