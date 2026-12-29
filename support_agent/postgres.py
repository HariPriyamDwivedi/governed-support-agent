"""The shared Postgres connections, used for conversations (sessions.py) and
vector search (vector_store.py) when SUPPORT_AGENT_POSTGRES is set."""

from __future__ import annotations

import os
import threading

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

THREADS_TABLE = "CREATE TABLE IF NOT EXISTS threads (thread_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL)"
START_TIMEOUT = 30  # seconds to wait for Postgres when the service starts

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def pool() -> ConnectionPool | None:
    """Opened, with its tables made, on first use. None without Postgres."""
    global _pool
    url = os.environ.get("SUPPORT_AGENT_POSTGRES")
    if not url:
        return None
    with _lock:
        if _pool is None:
            opened = ConnectionPool(
                url, min_size=1, max_size=10, open=False,
                check=ConnectionPool.check_connection,  # replaces connections lost when Postgres restarts
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},  # what PostgresSaver needs
            )
            try:
                opened.open(wait=True, timeout=START_TIMEOUT)
                PostgresSaver(opened).setup()
                with opened.connection() as db:
                    db.execute(THREADS_TABLE)
            except BaseException:
                opened.close()
                raise
            _pool = opened
        return _pool


def close() -> None:
    global _pool
    with _lock:
        if _pool:
            _pool.close()
        _pool = None
