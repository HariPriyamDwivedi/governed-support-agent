"""What the web app shows: chat messages, files, and cases for a manager.

A case is one thing a person must do: decide a refund, or answer a ticket.
Kept in Postgres when it is set up, otherwise in the SQLite file. Messages
hold placeholders, never the customer's own details.
"""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from support_agent import postgres
from support_agent.store import DEFAULT_DB, Store

TABLES = [
    """CREATE TABLE IF NOT EXISTS messages (
        message_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, role TEXT NOT NULL, body TEXT NOT NULL,
        status TEXT, ticket_id TEXT, refund_request_id TEXT, author TEXT, at DOUBLE PRECISION NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS messages_thread ON messages (thread_id, at)",
    """CREATE TABLE IF NOT EXISTS files (
        file_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, thread_id TEXT, message_id TEXT,
        kind TEXT NOT NULL, mime TEXT NOT NULL, size INTEGER NOT NULL, at DOUBLE PRECISION NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS files_thread ON files (thread_id)",
    """CREATE TABLE IF NOT EXISTS cases (
        case_id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL, thread_id TEXT NOT NULL,
        customer_id TEXT NOT NULL, order_id TEXT, amount INTEGER, question TEXT NOT NULL, ref TEXT,
        opened_at DOUBLE PRECISION NOT NULL, closed_at DOUBLE PRECISION, closed_by TEXT)""",
    "CREATE INDEX IF NOT EXISTS cases_status ON cases (status, opened_at)",
    "CREATE INDEX IF NOT EXISTS cases_thread ON cases (thread_id)",
    "CREATE INDEX IF NOT EXISTS threads_customer ON threads (customer_id)",
]


class Desk:
    def __init__(self) -> None:
        self._pool = postgres.pool()
        self._path = Path(os.getenv("SUPPORT_AGENT_DB") or DEFAULT_DB)
        if not self._pool:
            Store(self._path)  # makes the file and the threads table
        for statement in TABLES:
            self._run(statement)

    def _run(self, sql: str, *values: Any) -> list[dict]:
        if self._pool:
            with self._pool.connection() as db:
                cursor = db.execute(sql.replace("?", "%s"), values)
                return cursor.fetchall() if cursor.description else []
        with closing(sqlite3.connect(self._path)) as db, db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, values).fetchall()]

    # ── messages ─────────────────────────────────────────────────────────
    def add_message(self, thread_id: str, role: str, body: str, status: Optional[str] = None,
                    ticket_id: Optional[str] = None, refund_request_id: Optional[str] = None,
                    author: Optional[str] = None) -> str:
        message_id = uuid.uuid4().hex
        self._run("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", message_id, thread_id, role, body,
                  status, ticket_id, refund_request_id, author, time.time())
        return message_id

    def messages(self, thread_id: str) -> list[dict]:
        rows = self._run("SELECT * FROM messages WHERE thread_id = ? ORDER BY at", thread_id)
        files = self._run("SELECT * FROM files WHERE thread_id = ? ORDER BY at", thread_id)
        return [{**row, "files": [f for f in files if f["message_id"] == row["message_id"]]} for row in rows]

    def conversations(self, customer_id: str) -> list[dict]:
        return self._run(
            """SELECT t.thread_id, MAX(m.at) AS updated_at,
                 (SELECT body FROM messages f WHERE f.thread_id = t.thread_id ORDER BY f.at LIMIT 1) AS title,
                 (SELECT COUNT(*) FROM cases c WHERE c.thread_id = t.thread_id AND c.status = 'open') AS open_cases
               FROM threads t JOIN messages m ON m.thread_id = t.thread_id
               WHERE t.customer_id = ? GROUP BY t.thread_id ORDER BY updated_at DESC LIMIT 30""", customer_id)

    # ── files ────────────────────────────────────────────────────────────
    def add_file(self, file_id: str, customer_id: str, kind: str, mime: str, size: int) -> dict:
        self._run("INSERT INTO files VALUES (?, ?, NULL, NULL, ?, ?, ?, ?)", file_id, customer_id, kind, mime, size, time.time())
        return self.file(file_id)  # type: ignore[return-value]

    def file(self, file_id: str) -> Optional[dict]:
        rows = self._run("SELECT * FROM files WHERE file_id = ?", file_id)
        return rows[0] if rows else None

    def attach(self, file_ids: list[str], thread_id: str, message_id: str) -> None:
        for file_id in file_ids:
            self._run("UPDATE files SET thread_id = ?, message_id = ? WHERE file_id = ? AND thread_id IS NULL",
                      thread_id, message_id, file_id)

    def forget_files(self, before: float) -> list[str]:
        """Drop files older than this, except where a person still has to look."""
        old = self._run(
            """SELECT file_id FROM files WHERE at < ? AND NOT EXISTS
                 (SELECT 1 FROM cases c WHERE c.thread_id = files.thread_id AND c.status = 'open')""", before)
        for row in old:
            self._run("DELETE FROM files WHERE file_id = ?", row["file_id"])
        return [row["file_id"] for row in old]

    # ── cases ────────────────────────────────────────────────────────────
    def open_case(self, kind: str, thread_id: str, customer_id: str, question: str, order_id: Optional[str] = None,
                  amount: Optional[int] = None, ref: Optional[str] = None) -> None:
        """A conversation can have one refund waiting, however often it is asked about."""
        if kind == "refund" and self._run(
            "SELECT 1 FROM cases WHERE thread_id = ? AND kind = 'refund' AND status = 'open'", thread_id):
            return
        self._run("INSERT INTO cases VALUES (?, ?, 'open', ?, ?, ?, ?, ?, ?, ?, NULL, NULL)", uuid.uuid4().hex, kind,
                  thread_id, customer_id, order_id, amount, question, ref, time.time())

    def cases(self, open_only: bool) -> list[dict]:
        if open_only:
            return self._run("SELECT * FROM cases WHERE status = 'open' ORDER BY opened_at LIMIT 200")
        return self._run("SELECT * FROM cases WHERE status <> 'open' ORDER BY closed_at DESC LIMIT 50")

    def case(self, case_id: str) -> Optional[dict]:
        rows = self._run("SELECT * FROM cases WHERE case_id = ?", case_id)
        return rows[0] if rows else None

    def has_case(self, thread_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM cases WHERE thread_id = ? LIMIT 1", thread_id))

    def close_refund(self, thread_id: str, status: str, by: str, ref: Optional[str]) -> None:
        self._run("""UPDATE cases SET status = ?, closed_by = ?, ref = ?, closed_at = ?
                     WHERE thread_id = ? AND kind = 'refund' AND status = 'open'""", status, by, ref, time.time(), thread_id)

    def close_ticket(self, case_id: str, by: str) -> bool:
        """True for the one person who closed it, if two reply at once."""
        return bool(self._run("""UPDATE cases SET status = 'answered', closed_by = ?, closed_at = ?
                     WHERE case_id = ? AND kind = 'ticket' AND status = 'open' RETURNING case_id""", by, time.time(), case_id))
