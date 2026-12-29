"""Where conversations live: every saved step, refunds waiting for a manager,
and which customer owns each conversation.

With SUPPORT_AGENT_POSTGRES set (docker compose does this) they are kept in
Postgres; otherwise in SQLite files, so run.py and the tests need no server.

Indexes. Every lookup is by conversation id, so each table's primary key
starts with thread_id, and Postgres builds a B-tree index for each one:
    threads            (thread_id)                        who owns this?
    checkpoints        (thread_id, ns, checkpoint_id)     its latest step
    checkpoint_blobs   (thread_id, ns, channel, version)  that step's values
    checkpoint_writes  (thread_id, ns, checkpoint_id, task_id, idx)
The last three tables belong to LangGraph, which creates and upgrades them. It
also adds an index on thread_id alone to each, used to read a conversation's
values and to delete it.
tests/test_sessions.py checks with EXPLAIN that these indexes are used.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from support_agent import postgres
from support_agent.graph import ROOT, make_checkpointer
from support_agent.store import get_store

OWNER_SQL = "SELECT customer_id FROM threads WHERE thread_id = %s"


class Threads(Protocol):
    def add_thread(self, thread_id: str, customer_id: str) -> None: ...
    def thread_owner(self, thread_id: str) -> str | None: ...


class PostgresThreads:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def add_thread(self, thread_id: str, customer_id: str) -> None:
        with self._pool.connection() as db:
            db.execute("INSERT INTO threads VALUES (%s, %s)", (thread_id, customer_id))

    def thread_owner(self, thread_id: str) -> str | None:
        with self._pool.connection() as db:
            row = db.execute(OWNER_SQL, (thread_id,)).fetchone()
        return row["customer_id"] if row else None


def open_checkpointer() -> BaseCheckpointSaver:
    if pool := postgres.pool():
        return PostgresSaver(pool)
    return make_checkpointer(Path(os.environ.get("SUPPORT_AGENT_CHECKPOINTS") or ROOT / "data" / "checkpoints.sqlite"))


def open_threads() -> Threads:
    pool = postgres.pool()
    return PostgresThreads(pool) if pool else get_store()
