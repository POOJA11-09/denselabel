"""Database engine and session handling."""
from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


_settings = get_settings()
_is_sqlite = _settings.database_url.startswith("sqlite")
# SQLite (lab mode): wait up to 30 s for a lock instead of failing at once; several study
# participants may save at the same time.
_connect_args = {"check_same_thread": False, "timeout": 30} if _is_sqlite else {}
engine = create_engine(_settings.database_url, pool_pre_ping=True, connect_args=_connect_args)

if _is_sqlite:

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - exercised implicitly by every test
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA busy_timeout=30000")
        # rollback journal (not WAL): WAL needs shared memory and is unsafe on network file systems
        # such as the lab's NFS 'vault'. FULL sync: a committed annotation survives a crash.
        cur.execute("PRAGMA journal_mode=DELETE")
        cur.execute("PRAGMA synchronous=FULL")
        cur.close()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
