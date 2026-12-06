"""SQLModel database engine and session generator."""
import os
from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine
from src.config import DATA_DIR

DB_PATH = DATA_DIR / "medical_history.db"

ENGINE = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False, "timeout": 15})


@event.listens_for(ENGINE, "connect")
def _sqlite_pragmas(dbapi_connection, _record):
    # The chat runs turns in threads: WAL lets readers proceed during a write,
    # and busy_timeout waits instead of failing with "database is locked".
    cur = dbapi_connection.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=15000")
    cur.close()


def init_db() -> None:
    from src.db import models  # noqa: F401
    SQLModel.metadata.create_all(ENGINE)


def get_db_session():
    with Session(ENGINE) as session:
        yield session
