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

    def orders_of(self, customer_id: str) -> list[dict]:
        with self._connect() as db:
            orders = [json.loads(row[0]) for row in db.execute("SELECT data FROM orders")]
        return sorted((o for o in orders if o["customer_id"] == customer_id), key=lambda o: o["placed_on"], reverse=True)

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

    @staticmethod
    def _refund_check(db, order_id: str, amount: int) -> tuple[str | None, bool]:
        """The id this order and amount already has, if any, and whether the
        amount still fits in what was paid after every refund recorded so far."""
        same = db.execute(
            "SELECT id FROM refund_requests WHERE order_id = ? AND amount = ? ORDER BY id", (order_id, amount)
        ).fetchone()
        row = db.execute("SELECT data FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        paid = sum(item["price"] for item in json.loads(row[0])["items"]) if row else 0
        asked = db.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM refund_requests WHERE order_id = ?", (order_id,)
        ).fetchone()[0]
        return (f"RFD-{same[0]:04d}" if same else None), amount + asked <= paid

    def refund_check(self, order_id: str, amount: int) -> tuple[str | None, bool]:
        """Read-only look before asking a manager. Saving checks again."""
        with self._connect() as db:
            return self._refund_check(db, order_id.upper(), amount)

    def add_small_refund(self, order_id: str, amount: int, limit: int) -> str | None:
        """Record a refund no manager has seen, for support staff to handle.

        The same request again returns the id it already has. Returns None if
        this order's refunds would pass what was paid, or if the ones without
        an approver would add up to more than the limit. Checked and written
        in one transaction, so two requests at once can't both slip through."""
        order_id = order_id.upper()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing, fits = self._refund_check(db, order_id, amount)
            if existing:
                return existing
            unapproved = db.execute(
                "SELECT COALESCE(SUM(amount), 0) FROM refund_requests WHERE order_id = ? AND approved_by IS NULL",
                (order_id,),
            ).fetchone()[0]
            if not fits or amount + unapproved > limit:
                return None
            cur = db.execute("INSERT INTO refund_requests (order_id, amount) VALUES (?, ?)", (order_id, amount))
        return f"RFD-{cur.lastrowid:04d}"

    def add_refund_request(self, order_id: str, amount: int, approved_by: str | None) -> str | None:
        """Record a refund a manager approved, under the same rules: the same
        order and amount keeps its id, and None if it would pass what was paid."""
        order_id = order_id.upper()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing, fits = self._refund_check(db, order_id, amount)
            if existing:
                return existing
            if not fits:
                return None
            cur = db.execute(
                "INSERT INTO refund_requests (order_id, amount, approved_by) VALUES (?, ?, ?)",
                (order_id, amount, approved_by),
            )
        return f"RFD-{cur.lastrowid:04d}"


def get_store() -> Store:
    return Store(Path(os.getenv("SUPPORT_AGENT_DB") or DEFAULT_DB))
