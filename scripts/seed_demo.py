"""CLI script to initialize SQLite tables and seed demo users, orders, memories, and a ticket."""

from app.db.database import SessionLocal, init_db, seed_if_empty


def main() -> None:
    """Initialize the database and seed demo records if empty."""
    init_db()
    db = SessionLocal()
    try:
        seed_if_empty(db)
        print("Database initialized and seeded.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
