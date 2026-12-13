from __future__ import annotations

import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from app.core.config import settings

logger = logging.getLogger(__name__)

_connect_args: dict = {}
if (settings.DATABASE_URL or "").startswith("postgresql"):
    _connect_args["connect_timeout"] = 10

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
    connect_args=_connect_args,
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_standalone_db() -> Session:
    return SessionLocal()


def dispose_engine() -> None:
    try:
        engine.dispose()
    except Exception as exc:
        logger.warning("Failed to dispose AI DB engine: %s", exc)
