"""A small SQLite database for orders, tickets and refund requests.

Orders are reloaded from data/orders.json every time the database opens.
The file lives at $SUPPORT_AGENT_DB (default data/runtime.sqlite, git-ignored),
so tests can point it at a temporary file.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DB = DATA_DIR / "runtime.sqlite"
ORDERS_SEED = DATA_DIR / "orders.json"

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (order_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, summary TEXT NOT NULL, order_id TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS refund_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, amount INTEGER NOT NULL,
    approved_by TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS threads (thread_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)
            # Orders are reference data: reload them every time so the database
            # never drifts from data/orders.json.
            db.execute("DELETE FROM orders")
            for order in json.loads(ORDERS_SEED.read_text()):
                db.execute("INSERT INTO orders VALUES (?, ?)", (order["order_id"], json.dumps(order)))

    @contextmanager
    def _connect(self):
        """Commit on success, roll back on error, and always close."""
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get_order(self, order_id: str, customer_id: str | None) -> dict | None:
        """The order, only if it belongs to this customer. Anyone else gets None,
        exactly as for an order that doesn't exist, so nothing leaks."""
        if not customer_id:
            return None
        with self._connect() as db:
            row = db.execute("SELECT data FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone()
        order = json.loads(row[0]) if row else None
        return order if order and order.get("customer_id") == customer_id else None

    def order_exists(self, order_id: str) -> bool:
        with self._connect() as db:
            return db.execute("SELECT 1 FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone() is not None

    def add_thread(self, thread_id: str, customer_id: str) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO threads VALUES (?, ?)", (thread_id, customer_id))

    def thread_owner(self, thread_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT customer_id FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
        return row[0] if row else None

    def add_ticket(self, summary: str, order_id: str | None) -> str:
        with self._connect() as db:
            cur = db.execute("INSERT INTO tickets (summary, order_id) VALUES (?, ?)", (summary, order_id))
        return f"TKT-{cur.lastrowid:04d}"

    def add_refund_request(self, order_id: str, amount: int, approved_by: str | None) -> str:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO refund_requests (order_id, amount, approved_by) VALUES (?, ?, ?)",
                (order_id.upper(), amount, approved_by),
            )
        return f"RFD-{cur.lastrowid:04d}"


def get_store() -> Store:
    return Store(Path(os.getenv("SUPPORT_AGENT_DB") or DEFAULT_DB))
