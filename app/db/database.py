"""Database engine, session factory, schema initialization, and demo seeding.

Uses synchronous SQLAlchemy with SQLite so beginners can follow the data flow
without async session complexity.
"""

import json
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from app.config import settings
from app.db.models import Base, User, Memory, Order, Ticket


def create_db_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine configured for SQLite or another URL."""
    url = database_url or settings.database_url
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        # Ensure parent directory exists for file-based SQLite databases.
        if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
            db_path = Path(url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, connect_args=connect_args, future=True)


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def init_db(target_engine=None) -> None:
    """Create all database tables if they do not yet exist."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)


def check_db_health(db: Session) -> bool:
    """Run a lightweight query to verify that the database is reachable."""
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def seed_if_empty(db: Session, orders_file: Path | None = None) -> None:
    """Populate demo orders and a sample user/memory/ticket when tables are empty."""
    path = orders_file or settings.orders_file
    if db.query(Order).count() == 0 and path.exists():
        orders_data = json.loads(path.read_text(encoding="utf-8"))
        for item in orders_data:
            db.add(
                Order(
                    order_id=item["order_id"],
                    user_external_id=item["user_external_id"],
                    status=item["status"],
                    item=item["item"],
                    eta_date=item["eta_date"],
                )
            )
        db.commit()

    if db.query(User).count() == 0:
        demo_user = User(external_id="user_1")
        other_user = User(external_id="user_2")
        db.add_all([demo_user, other_user])
        db.flush()

        db.add(
            Memory(
                user_id=demo_user.id,
                fact="Prefers email updates over phone calls",
                normalized_key="prefers email updates over phone calls",
                source_session_id="demo-session-1",
            )
        )
        db.add(
            Ticket(
                user_id=demo_user.id,
                summary="Initial demo inquiry about shipping speed",
                priority="low",
                status="open",
                idempotency_key="seed-ticket-1",
            )
        )
        db.commit()
